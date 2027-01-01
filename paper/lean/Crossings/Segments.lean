import Crossings.Rays
import Crossings.Karney

/-!
# Segments that are shortest paths

A segment of a geodesic is a shortest path (`Crossings.IsShortest`) if no curve with the same ends is
shorter, and it is the only shortest path (`Crossings.OnlyShortest`) if all other curves are longer. This
file collects what is true for both notions on all prolate ellipsoids. The main result is
`Crossings.IsShortest.onlyShortest`: a piece of a shortest path that ends before its end is the only
shortest path between its ends.
-/

open Real Set Filter Topology

namespace Crossings

variable {f : ℝ}

/-! ### Arcs of geodesics -/

section arcs

variable {g : Geodesic} {u v q : ℝ}

/-- The arc of the geodesic `g` from `u` to `v` is a shortest path between its ends. -/
def IsShortest (f : ℝ) (g : Geodesic) (u v : ℝ) : Prop :=
  ∀ l, Linked f (g.point f u) (g.point f v) l → |g.length f v - g.length f u| ≤ l

lemma strictMono_length (hf : f < 1) (g : Geodesic) : StrictMono (g.length f) :=
  strictMono_len g.circle (ecc_lt_one hf)

lemma IsShortest.symm (h : IsShortest f g u v) : IsShortest f g v u := fun l hl => by
  rw [abs_sub_comm]; exact h l (Linked.symm hl)

/-- A part of a shortest path is a shortest path. -/
lemma IsShortest.part (hf : f < 1) (h : IsShortest f g u v) {a c : ℝ} (ha : a ∈ Icc u v)
    (hc : c ∈ Icc u v) : IsShortest f g a c := by
  have mono := (strictMono_length hf g).monotone
  have key : ∀ {a c : ℝ}, a ∈ Icc u v → c ∈ Icc u v → a ≤ c → IsShortest f g a c :=
    fun {a c} ha hc hac l hl => by
      have h1 := h _ (((Linked.geodesic g hf u a).trans hl).trans (Linked.geodesic g hf c v))
      rw [abs_of_nonneg (sub_nonneg.2 (mono ha.1)), abs_of_nonneg (sub_nonneg.2 (mono hc.2)),
        abs_of_nonneg (sub_nonneg.2 (mono (ha.1.trans ha.2)))] at h1
      rw [abs_of_nonneg (sub_nonneg.2 (mono hac))]
      linarith
  rcases le_total a c with hac | hac
  · exact key ha hc hac
  · exact (key hc ha hac).symm

/-- A shortest path passes every point once. -/
lemma IsShortest.injOn (hf : f < 1) (h : IsShortest f g u v) {a c : ℝ} (ha : a ∈ Icc u v)
    (hc : c ∈ Icc u v) (hac : g.point f a = g.point f c) : a = c := by
  have h1 := h.part hf ha hc 0 (by rw [hac]; exact Linked.refl (g.point_mem hf c) le_rfl)
  have h2 : g.length f c - g.length f a = 0 := abs_eq_zero.1 (le_antisymm h1 (abs_nonneg _))
  exact (strictMono_length hf g).injective (by linarith)

/-- The only shortest path is a shortest path. -/
lemma OnlyShortest.isShortest (hf : f < 1) (h : OnlyShortest f g u v) (huv : u ≤ v) :
    IsShortest f g u v := by
  rintro l ⟨h0, c, p, q, hc, hv⟩
  have mono := (strictMono_length hf g).monotone huv
  rw [abs_of_nonneg (by linarith)]
  refine (ENNReal.ofReal_le_ofReal_iff h0).1 (le_trans ?_ hv)
  rw [← g.eVariationOn_point hf huv]
  by_cases hF : Follows f c p q g u v
  · obtain ⟨φ, hφc, hφm, hφp, hφq, hφ⟩ := hF
    have h1 : eVariationOn c (Icc p q) = eVariationOn (g.point f ∘ φ) (Icc p q) :=
      eVariationOn.eq_of_eqOn fun t ht => hφ t ht
    rw [h1, eVariationOn.comp_eq_of_monotoneOn _ _ hφm]
    refine eVariationOn.mono _ ?_
    have := intermediate_value_Icc hc.le hφc
    rwa [hφp, hφq] at this
  · exact (h c p q hc hF).le

end arcs

/-! ### Directions along a geodesic -/

/-- A direction in which both arcs `r` and `c` lie. -/
lemma exists_sign {q r c : ℝ} (h : 0 ≤ (c - q) * (r - q)) :
    ∃ s : ℝ, (s = 1 ∨ s = -1) ∧ 0 ≤ s * (r - q) ∧ 0 ≤ s * (c - q) := by
  rcases lt_trichotomy q r with h1 | h1 | h1
  · refine ⟨1, Or.inl rfl, by linarith, ?_⟩
    rw [one_mul]
    by_contra hcon
    push Not at hcon
    nlinarith
  · rcases le_total q c with h2 | h2
    · exact ⟨1, Or.inl rfl, by linarith, by linarith⟩
    · exact ⟨-1, Or.inr rfl, by linarith, by linarith⟩
  · refine ⟨-1, Or.inr rfl, by linarith, ?_⟩
    by_contra hcon
    push Not at hcon
    nlinarith

lemma signed_length (hf : f < 1) (g : Geodesic) {q r s : ℝ} (hs : s = 1 ∨ s = -1)
    (h : 0 ≤ s * (r - q)) :
    s * (g.length f r - g.length f q) = |g.length f r - g.length f q| := by
  have mono := (strictMono_length hf g).monotone
  rcases hs with rfl | rfl
  · rw [abs_of_nonneg (sub_nonneg.2 (mono (by linarith)))]; ring
  · rw [abs_of_nonpos (sub_nonpos.2 (mono (by linarith)))]; ring

/-- A part of a geodesic on which the longitude changes by at most `π` is a shortest path. The meridians
are excluded, because their longitude jumps at the poles. -/
lemma isShortest_of_lon (hf : f ≤ 0) (g : Geodesic) (hS : 0 < g.S) {q c : ℝ}
    (h : |lon (ecc f) g.S g.C c - lon (ecc f) g.S g.C q| ≤ π) : IsShortest f g q c := by
  have hf1 : f < 1 := by linarith
  have mono := (strictMono_length hf1 g).monotone
  rcases le_total q c with hqc | hqc
  · intro l hl
    rw [abs_of_nonneg (sub_nonneg.2 (mono hqc))]
    exact shortest_of_lon hf g hS hqc ((le_abs_self _).trans h) hl
  · refine IsShortest.symm fun l hl => ?_
    rw [abs_of_nonneg (sub_nonneg.2 (mono hqc))]
    exact shortest_of_lon hf g hS hqc (by rw [abs_sub_comm] at h; exact (le_abs_self _).trans h) hl

/-! ### A second shortest path -/

section second

variable {g : Geodesic} {u v q : ℝ} {A B γ h : ℝ → Space} {p c s : ℝ}

/-- The length of a part of a path. -/
lemma variation_path (hf : f ≤ 0) (hA : A ∈ paths f) {a b : ℝ} (hab : a ≤ b) :
    eVariationOn A (Icc a b) ≤ ENNReal.ofReal ((1 - f) * (b - a)) := by
  obtain ⟨β, l, α, rfl⟩ := hA
  have := eVariationOn_le_of_deriv (L := fun t => (1 - f) * t) (L' := fun _ => (1 - f) * 1) hab
    (fun t _ => hasDerivAt_path (β := β) (l := l) (α := α) hf t)
    (fun t _ => (hasDerivAt_id' t).const_mul (1 - f))
    (fun t _ => by rw [norm_velocity_path hf, mul_one])
  rwa [← mul_sub] at this

lemma continuous_path (hf : f ≤ 0) (hA : A ∈ paths f) : Continuous A := by
  obtain ⟨β, l, α, rfl⟩ := hA
  exact continuous_iff_continuousAt.2 fun t => (hasDerivAt_path hf t).continuousAt

/-- The path `A` backward and then the path `B`. -/
noncomputable def joined (A B : ℝ → Space) (t : ℝ) : Space := if t ≤ 0 then A (-t) else B t

/-- If two paths from a point of the only shortest path lead to both of its ends, and if they are together
not longer than it, then they run on it. -/
theorem joined_follow (hf : f ≤ 0) (hO : OnlyShortest f g u v) (huv : u ≤ v) (hq : q ∈ Icc u v)
    (hA : A ∈ paths f) (hB : B ∈ paths f) (hA0 : A 0 = g.point f q) (hB0 : B 0 = g.point f q)
    (hp : 0 ≤ p) (hc : 0 ≤ c) (hAp : A p = g.point f u) (hBc : B c = g.point f v)
    (hlen : (1 - f) * (p + c) = g.length f v - g.length f u) :
    ∃ φ : ℝ → ℝ, ContinuousOn φ (Icc (-p) c) ∧ MonotoneOn φ (Icc (-p) c) ∧ φ 0 = q ∧
      (∀ t ∈ Icc 0 p, A t = g.point f (φ (-t))) ∧ ∀ t ∈ Icc 0 c, B t = g.point f (φ t) := by
  have hf1 : f < 1 := by linarith
  have hb : 0 < 1 - f := by linarith
  have cA := continuous_path hf hA
  have cB := continuous_path hf hB
  have hA' : (fun t => A (-t)) ∈ paths f := by
    obtain ⟨β, l, α, rfl⟩ := hA
    exact ⟨β, l, α + π, path_reverse hf⟩
  have hmem : ∀ {A : ℝ → Space}, A ∈ paths f → ∀ t, A t ∈ ellipsoid f := by
    rintro _ ⟨β, l, α, rfl⟩ t; exact path_mem hf1 t
  have j1 : ∀ t ≤ 0, joined A B t = A (-t) := fun t ht => if_pos ht
  have j2 : ∀ t, 0 ≤ t → joined A B t = B t := fun t ht => by
    rcases ht.eq_or_lt with h | h
    · rw [← h, j1 0 le_rfl, neg_zero, hA0, hB0]
    · exact if_neg (not_le.2 h)
  have cJ : Continuous (joined A B) := by
    unfold joined
    refine Continuous.if_le (cA.comp continuous_neg) cB continuous_id continuous_const ?_
    rintro t rfl
    rw [neg_zero, hA0, hB0]
  have hpath : IsPath f (joined A B) (-p) c (g.point f u) (g.point f v) := by
    refine ⟨by linarith, cJ.continuousOn, fun t _ => ?_, ?_, ?_⟩
    · rcases le_total t 0 with h | h
      · rw [j1 t h]; exact hmem hA _
      · rw [j2 t h]; exact hmem hB _
    · rw [j1 _ (by linarith), neg_neg, hAp]
    · rw [j2 _ hc, hBc]
  have hvar : eVariationOn (joined A B) (Icc (-p) c) ≤
      ENNReal.ofReal (g.length f v - g.length f u) := by
    have h1 := eVariationOn.Icc_add_Icc (joined A B) (s := univ) (show -p ≤ 0 by linarith) hc
      (mem_univ _)
    simp only [univ_inter] at h1
    have h2 : eVariationOn (joined A B) (Icc (-p) 0) = eVariationOn (fun t => A (-t)) (Icc (-p) 0) :=
      eVariationOn.eq_of_eqOn fun t ht => j1 t ht.2
    have h3 : eVariationOn (joined A B) (Icc 0 c) = eVariationOn B (Icc 0 c) :=
      eVariationOn.eq_of_eqOn fun t ht => j2 t ht.1
    rw [← h1, h2, h3, ← hlen]
    have h4 := variation_path hf hA' (show -p ≤ 0 by linarith)
    have h5 := variation_path hf hB hc
    refine (add_le_add h4 h5).trans (le_of_eq ?_)
    rw [← ENNReal.ofReal_add (by nlinarith) (by nlinarith)]
    congr 1; ring
  have hF : Follows f (joined A B) (-p) c g u v := by
    by_contra hcon
    have h1 := hO _ _ _ hpath hcon
    rw [g.eVariationOn_point hf1 huv] at h1
    exact absurd hvar (not_le.2 h1)
  obtain ⟨φ, hφc, hφm, hφp, hφq, hφ⟩ := hF
  have h0 : (0 : ℝ) ∈ Icc (-p) c := ⟨by linarith, hc⟩
  refine ⟨φ, hφc, hφm, ?_, fun t ht => ?_, fun t ht => ?_⟩
  · have h1 := hφ 0 h0
    rw [j2 0 le_rfl, hB0] at h1
    refine ((hO.isShortest hf1 huv).injOn hf1 hq ⟨?_, ?_⟩ h1).symm
    · have := hφm (left_mem_Icc.2 (by linarith)) h0 h0.1
      rwa [hφp] at this
    · have := hφm h0 (right_mem_Icc.2 (by linarith)) hc
      rwa [hφq] at this
  · rw [← hφ (-t) ⟨by linarith [ht.2], by linarith [ht.1]⟩, j1 (-t) (by linarith [ht.1]), neg_neg]
  · rw [← hφ t ⟨by linarith [ht.1], ht.2⟩, j2 t ht.1]

end second

/-! ### Pieces of shortest paths -/

section pieces

variable {g : Geodesic} {u v v' : ℝ}

/-- Every point of a curve that is not longer than a shortest path lies on this path, if the path can be
continued as a shortest path. -/
lemma exists_arc_of_short_curve (hf : f ≤ 0) (h : IsShortest f g u v')
    (huv : u ≤ v) (hvv : v < v') {z : Space} {l₁ l₂ : ℝ} (h₁ : Linked f (g.point f u) z l₁)
    (h₂ : Linked f z (g.point f v) l₂) (hl : l₁ + l₂ ≤ g.length f v - g.length f u) :
    ∃ σ ∈ Icc u v, z = g.point f σ := by
  have hf1 : f < 1 := by linarith
  have hb : 0 < 1 - f := by linarith
  have mono := strictMono_length hf1 g
  have hz : z ∈ ellipsoid f := by
    obtain ⟨_, c, p, q, hc, _⟩ := h₁
    rw [← hc.finish]; exact hc.mem q (right_mem_Icc.2 hc.le)
  obtain ⟨γ, hγ, hσ⟩ := exists_path hf g u (Or.inl rfl)
  simp only [one_mul] at hσ
  have γ0 : γ 0 = g.point f u := by have := hσ u; rwa [sub_self, zero_div] at this
  set D := (g.length f v - g.length f u) / (1 - f) with hD
  have hbD : (1 - f) * D = g.length f v - g.length f u := by rw [hD]; field_simp
  have D0 : 0 ≤ D := div_nonneg (by linarith [mono.monotone huv]) hb.le
  -- `γ` is a shortest path beyond the length `D`
  have hS' : ∀ L, Linked f (γ 0) (γ ((g.length f v' - g.length f u) / (1 - f))) L →
      (1 - f) * ((g.length f v' - g.length f u) / (1 - f)) ≤ L := fun L hL => by
    rw [γ0, hσ] at hL
    rw [mul_div_cancel₀ _ hb.ne']
    exact (le_abs_self _).trans (h _ hL)
  have hDD : D < (g.length f v' - g.length f u) / (1 - f) :=
    div_lt_div_of_pos_right (by linarith [mono hvv]) hb
  have hS : ∀ L, Linked f (γ 0) (γ D) L → (1 - f) * D ≤ L := fun L hL => by
    have h1 := hS' _ (hL.trans (linked_paths hf hγ D _))
    rw [abs_of_nonneg (sub_nonneg.2 hDD.le), mul_sub] at h1
    linarith
  -- Shortest paths to `z` and from there
  obtain ⟨k, hk, d₁, p₁, k0, k1, m₁⟩ := exists_shortest_path hf (g.point_mem hf1 u) hz
  obtain ⟨m, hm, d₂, p₂, m0, m1, m₂⟩ := exists_shortest_path hf hz (g.point_mem hf1 v)
  have e₁ := m₁ _ h₁
  have e₂ := m₂ _ h₂
  have hsum : d₁ + d₂ ≤ D := by
    refine le_of_mul_le_mul_left ?_ hb
    rw [mul_add, hbD]; linarith
  have hγD : γ D = g.point f v := hσ v
  have hd : d₁ + d₂ = D := by
    refine le_antisymm hsum (le_of_mul_le_mul_left (hS _ ?_) hb)
    have a₁ := linked_paths hf hk 0 d₁
    have a₂ := linked_paths hf hm 0 d₂
    rw [k0, k1, sub_zero, abs_of_nonneg p₁] at a₁
    rw [m0, m1, sub_zero, abs_of_nonneg p₂] at a₂
    rw [γ0, hγD, mul_add]; exact a₁.trans a₂
  -- The place on `γ`
  obtain ⟨s, s0, s1, hs⟩ : ∃ s, 0 ≤ s ∧ s ≤ D ∧ z = γ s := by
    rcases p₁.eq_or_lt with q₁ | q₁
    · exact ⟨0, le_rfl, D0, by rw [γ0, ← k0, ← k1, ← q₁]⟩
    rcases p₂.eq_or_lt with q₂ | q₂
    · exact ⟨D, D0, le_rfl, by rw [hγD, ← m0, ← m1, ← q₂]⟩
    have hr : (fun t => k (d₁ + -t)) ∈ paths f := by
      obtain ⟨β, l, α, rfl⟩ := hk
      obtain ⟨l', hl'⟩ := exists_coordinates hf1 (path_mem (β := β) (l := l) (α := α) hf1 d₁)
      obtain ⟨α', h⟩ := path_shift hf hl'
      refine ⟨lat f (path f β l α d₁), l', α' + π, ?_⟩
      rw [← path_reverse hf]
      funext t; exact h (-t)
    have h1 := no_corner hf hr hm (by simp [k1, m0]) q₁ q₂ fun L hL => by
      rw [hd]
      refine hS L ?_
      rw [γ0, hγD, ← k0, ← m1]; simpa using hL
    have h2 : k D = γ D := by
      have := congrFun h1 d₂
      simp only [neg_neg] at this
      rw [← hd, this, m1, hd, hγD]
    have h3 := eq_of_shortest hf hγ hk (γ0.trans k0.symm) (by linarith) h2.symm hS' hDD
    exact ⟨d₁, p₁, by linarith, by rw [h3, k1]⟩
  -- The arc that belongs to this length
  obtain ⟨σ, hσl⟩ := surjective_reach (e := ecc f) (β := 0) (α := g.azi) (ecc_nonpos hf)
    (g.length f u + (1 - f) * s)
  rw [← g.length_eq_reach] at hσl
  refine ⟨σ, ⟨mono.le_iff_le.1 ?_, mono.le_iff_le.1 ?_⟩, ?_⟩
  · rw [hσl]; nlinarith
  · rw [hσl]
    have := mul_le_mul_of_nonneg_left s1 hb.le
    rw [hbD] at this; linarith
  · rw [hs, ← hσ σ, hσl]; congr 1; field_simp; ring

/-- **A piece of a shortest path** that ends before its end is the only shortest path between its ends. -/
theorem IsShortest.onlyShortest (hf : f ≤ 0) (h : IsShortest f g u v') (huv : u ≤ v) (hvv : v < v') :
    OnlyShortest f g u v := by
  have hf1 : f < 1 := by linarith
  have mono := (strictMono_length hf1 g).monotone
  have hshort : IsShortest f g u v :=
    h.part hf1 (left_mem_Icc.2 (huv.trans hvv.le)) ⟨huv, hvv.le⟩
  intro c p q hc hF
  by_contra hcon
  push Not at hcon
  rw [g.eVariationOn_point hf1 huv] at hcon
  apply hF
  have hfin := ne_top_of_le_ne_top ENNReal.ofReal_ne_top hcon
  -- The parts of the curve
  have sub : ∀ {a b : ℝ}, p ≤ a → b ≤ q → eVariationOn c (Icc a b) ≠ ⊤ := fun ha hb =>
    ne_top_of_le_ne_top hfin (eVariationOn.mono c (Icc_subset_Icc ha hb))
  have link : ∀ {a b : ℝ}, p ≤ a → a ≤ b → b ≤ q →
      Linked f (c a) (c b) (eVariationOn c (Icc a b)).toReal := fun {a b} ha hab hb =>
    ⟨ENNReal.toReal_nonneg, c, a, b, ⟨hab, hc.continuousOn.mono (Icc_subset_Icc ha hb),
      fun t ht => hc.mem t ⟨ha.trans ht.1, ht.2.trans hb⟩, rfl, rfl⟩,
      (ENNReal.ofReal_toReal (sub ha hb)).ge⟩
  have split : ∀ {a b d : ℝ}, p ≤ a → a ≤ b → b ≤ d → d ≤ q → (eVariationOn c (Icc a d)).toReal =
      (eVariationOn c (Icc a b)).toReal + (eVariationOn c (Icc b d)).toReal :=
    fun {a b d} ha hab hbd hd => by
      have h1 := eVariationOn.Icc_add_Icc c (s := univ) hab hbd (mem_univ _)
      simp only [univ_inter] at h1
      rw [← h1, ENNReal.toReal_add (sub ha (hbd.trans hd)) (sub (ha.trans hab) hd)]
  have total : (eVariationOn c (Icc p q)).toReal ≤ g.length f v - g.length f u :=
    ENNReal.toReal_le_of_le_ofReal (by linarith [mono huv]) hcon
  -- Every point of the curve lies on the piece
  have on : ∀ t : ℝ, ∃ σ ∈ Icc u v, t ∈ Icc p q → c t = g.point f σ := fun t => by
    by_cases ht : t ∈ Icc p q
    · have h1 := link le_rfl ht.1 ht.2
      have h2 := link ht.1 ht.2 le_rfl
      rw [hc.start] at h1
      rw [hc.finish] at h2
      obtain ⟨σ, hσ, h3⟩ := exists_arc_of_short_curve hf h huv hvv h1 h2
        (by rw [← split le_rfl ht.1 ht.2 le_rfl]; exact total)
      exact ⟨σ, hσ, fun _ => h3⟩
    · exact ⟨u, left_mem_Icc.2 huv, fun h => absurd h ht⟩
  choose φ hφm hφ using on
  refine ⟨φ, ?_, ?_, ?_, ?_, fun t ht => hφ t ht⟩
  · -- The inverse of a continuous injective function on a compact interval is continuous
    rw [continuousOn_iff_isClosed]
    intro K hK
    refine ⟨Icc p q ∩ c ⁻¹' (g.point f '' (K ∩ Icc u v)), ?_, ?_⟩
    · refine hc.continuousOn.preimage_isClosed_of_isClosed isClosed_Icc ?_
      exact ((isCompact_Icc.inter_left hK).image (continuous_point g f)).isClosed
    · ext t
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨⟨h2, φ t, ⟨h1, hφm t⟩, (hφ t h2).symm⟩, h2⟩
      · rintro ⟨⟨h2, σ, ⟨h3, h4⟩, h5⟩, -⟩
        refine ⟨?_, h2⟩
        have h6 : σ = φ t := hshort.injOn hf1 h4 (hφm t) (h5.trans (hφ t h2))
        change φ t ∈ K
        rwa [← h6]
  · -- A curve that moves back is longer
    intro a ha b hb hab
    by_contra hlt
    push Not at hlt
    have h1 := hshort.part hf1 (left_mem_Icc.2 huv) (hφm a) _ (by
      have := link le_rfl ha.1 ha.2; rwa [hc.start, hφ a ha] at this)
    have h2 := hshort.part hf1 (hφm b) (right_mem_Icc.2 huv) _ (by
      have := link hb.1 hb.2 le_rfl; rwa [hc.finish, hφ b hb] at this)
    have h3 := split le_rfl ha.1 ha.2 le_rfl
    have h4 := split ha.1 hab hb.2 le_rfl
    have h5 : 0 ≤ (eVariationOn c (Icc a b)).toReal := ENNReal.toReal_nonneg
    have h6 := strictMono_length hf1 g hlt
    have h7 := (le_abs_self _).trans h1
    have h8 := (le_abs_self _).trans h2
    linarith
  · exact hshort.injOn hf1 (hφm p) (left_mem_Icc.2 huv)
      ((hφ p (left_mem_Icc.2 hc.le)).symm.trans hc.start)
  · exact hshort.injOn hf1 (hφm q) (right_mem_Icc.2 huv)
      ((hφ q (right_mem_Icc.2 hc.le)).symm.trans hc.finish)

end pieces

/-! ### Midpoints -/

/-- The end of a segment in the direction of another crossing. -/
lemma exists_end {u v q r : ℝ} (hq : q ∈ Icc u v) : ∃ s e o : ℝ, (s = 1 ∨ s = -1) ∧
    ((s = 1 ∧ e = v ∧ o = u) ∨ (s = -1 ∧ e = u ∧ o = v)) ∧ 0 ≤ s * (r - q) ∧ 0 ≤ s * (e - q) ∧
      0 ≤ s * (q - o) ∧ e ∈ Icc u v := by
  have huv := hq.1.trans hq.2
  rcases le_total q r with h | h
  · exact ⟨1, v, u, Or.inl rfl, Or.inl ⟨rfl, rfl, rfl⟩, by linarith, by linarith [hq.2],
      by linarith [hq.1], right_mem_Icc.2 huv⟩
  · exact ⟨-1, u, v, Or.inr rfl, Or.inr ⟨rfl, rfl, rfl⟩, by linarith, by linarith [hq.1],
      by linarith [hq.2], left_mem_Icc.2 huv⟩

/-- The gain of the distance from the midpoint between two crossings. -/
lemma midpoint_step {g : Geodesic} {u v q r s e o : ℝ}
    (hs : (s = 1 ∧ e = v ∧ o = u) ∨ (s = -1 ∧ e = u ∧ o = v))
    (he : 0 ≤ s * (g.length f e - g.length f q)) (ho : 0 ≤ s * (g.length f q - g.length f o)) :
    s * (g.length f r - g.length f q) - s * (g.length f e - g.length f q) ≤
      g.fromMidpoint f u v r - g.fromMidpoint f u v q := by
  unfold Geodesic.fromMidpoint
  rcases hs with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  · have h1 := le_abs_self (g.length f r - (g.length f o + g.length f e) / 2)
    have h2 : |g.length f q - (g.length f o + g.length f e) / 2| ≤
        (g.length f e - g.length f q) + (g.length f q - (g.length f o + g.length f e) / 2) := by
      rw [abs_le]; constructor <;> linarith
    linarith
  · have h1 := neg_le_abs (g.length f r - (g.length f e + g.length f o) / 2)
    have h2 : |g.length f q - (g.length f e + g.length f o) / 2| ≤
        (g.length f q - g.length f e) - (g.length f q - (g.length f e + g.length f o) / 2) := by
      rw [abs_le]; constructor <;> linarith
    linarith

end Crossings
