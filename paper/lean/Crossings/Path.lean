import Crossings.Ray

/-!
# Curves between two points and their lengths

`Linked f x y l` says that a continuous curve on the ellipsoid leads from `x` to `y` and that it is
not longer than `l`. A segment of a geodesic is a shortest path between its ends if its length is not
larger than any such number `l`.
-/

open Real Set Filter Topology

namespace Crossings

/-- A continuous curve on the ellipsoid leads from `x` to `y`, and it is not longer than `l`. -/
def Linked (f : ℝ) (x y : Space) (l : ℝ) : Prop :=
  0 ≤ l ∧ ∃ (c : ℝ → Space) (p q : ℝ), IsPath f c p q x y ∧
    eVariationOn c (Icc p q) ≤ ENNReal.ofReal l

/-- A curve with a known speed is not longer than the integral of a bound of the speed. -/
theorem eVariationOn_le_of_deriv {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c c' : ℝ → E}
    {L L' : ℝ → ℝ} {p q : ℝ} (hpq : p ≤ q) (hc : ∀ t ∈ Icc p q, HasDerivAt c (c' t) t)
    (hL : ∀ t ∈ Icc p q, HasDerivAt L (L' t) t) (h : ∀ t ∈ Icc p q, ‖c' t‖ ≤ L' t) :
    eVariationOn c (Icc p q) ≤ ENNReal.ofReal (L q - L p) := by
  have chord : ∀ {x y : ℝ}, x ∈ Icc p q → y ∈ Icc p q → x ≤ y → ‖c y - c x‖ ≤ L y - L x := by
    intro x y hx hy hxy
    have sub : ∀ t ∈ Icc x y, t ∈ Icc p q := fun t ht => ⟨hx.1.trans ht.1, ht.2.trans hy.2⟩
    exact image_norm_le_of_norm_deriv_right_le_deriv_boundary' (f := fun t => c t - c x) (f' := c')
      (B := fun t => L t - L x) (B' := L') (a := x) (b := y)
      (fun t ht => ((hc t (sub t ht)).sub_const _).continuousAt.continuousWithinAt)
      (fun t ht => ((hc t (sub t ⟨ht.1, ht.2.le⟩)).sub_const _).hasDerivWithinAt) (by simp)
      (fun t ht => ((hL t (sub t ht)).sub_const _).continuousAt.continuousWithinAt)
      (fun t ht => ((hL t (sub t ⟨ht.1, ht.2.le⟩)).sub_const _).hasDerivWithinAt)
      (fun t ht => h t (sub t ⟨ht.1, ht.2.le⟩)) ⟨hxy, le_rfl⟩
  refine iSup_le fun ⟨n, u, hu, hmem⟩ => ?_
  have mono : ∀ i, 0 ≤ L (u (i + 1)) - L (u i) := fun i =>
    (norm_nonneg _).trans (chord (hmem i) (hmem _) (hu (Nat.le_succ i)))
  calc ∑ i ∈ Finset.range n, edist (c (u (i + 1))) (c (u i))
      ≤ ∑ i ∈ Finset.range n, ENNReal.ofReal (L (u (i + 1)) - L (u i)) := by
        refine Finset.sum_le_sum fun i _ => ?_
        rw [edist_dist, dist_eq_norm]
        exact ENNReal.ofReal_le_ofReal (chord (hmem i) (hmem _) (hu (Nat.le_succ i)))
    _ = ENNReal.ofReal (∑ i ∈ Finset.range n, (L (u (i + 1)) - L (u i))) :=
        (ENNReal.ofReal_sum_of_nonneg fun i _ => mono i).symm
    _ = ENNReal.ofReal (L (u n) - L (u 0)) := by rw [Finset.sum_range_sub fun i => L (u i)]
    _ ≤ _ := by
        have h1 := (norm_nonneg _).trans (chord (left_mem_Icc.2 hpq) (hmem 0) (hmem 0).1)
        have h2 := (norm_nonneg _).trans (chord (hmem n) (right_mem_Icc.2 hpq) (hmem n).2)
        exact ENNReal.ofReal_le_ofReal (by linarith)

namespace Linked

variable {f : ℝ} {x y z : Space} {l l' : ℝ}

lemma mono (h : Linked f x y l) (hl : l ≤ l') : Linked f x y l' := by
  obtain ⟨h0, c, p, q, hc, hv⟩ := h
  exact ⟨h0.trans hl, c, p, q, hc, hv.trans (ENNReal.ofReal_le_ofReal hl)⟩

lemma refl (hx : x ∈ ellipsoid f) (hl : 0 ≤ l) : Linked f x x l :=
  ⟨hl, fun _ => x, 0, 0, ⟨le_rfl, continuousOn_const, fun _ _ => hx, rfl, rfl⟩, by
    rw [Icc_self, eVariationOn.subsingleton _ subsingleton_singleton]; exact zero_le⟩

lemma symm (h : Linked f x y l) : Linked f y x l := by
  obtain ⟨h0, c, p, q, hc, hv⟩ := h
  have hmaps : ∀ t ∈ Icc p q, p + q - t ∈ Icc p q := fun t ht =>
    ⟨by linarith [ht.2], by linarith [ht.1]⟩
  refine ⟨h0, fun t => c (p + q - t), p, q, ⟨hc.le, ?_, fun t ht => hc.mem _ (hmaps t ht), ?_, ?_⟩, ?_⟩
  · exact hc.continuousOn.comp (by fun_prop) hmaps
  · rw [show p + q - p = q by ring]; exact hc.finish
  · rw [show p + q - q = p by ring]; exact hc.start
  · refine le_trans (le_of_eq ?_) hv
    change eVariationOn (c ∘ fun t => p + q - t) (Icc p q) = _
    rw [eVariationOn.comp_eq_of_antitoneOn]
    · rw [image_const_sub_Icc]; congr 1; congr 1 <;> ring
    · intro s _ t _ hst; simp only; linarith

/-- Two curves one after the other. -/
lemma trans (h : Linked f x y l) (h' : Linked f y z l') : Linked f x z (l + l') := by
  obtain ⟨h0, c, p, q, hc, hv⟩ := h
  obtain ⟨h0', d, p', q', hd, hv'⟩ := h'
  set e : ℝ → Space := fun t => if t ≤ q then c t else d (t - q + p') with he
  have hr : q ≤ q + (q' - p') := by linarith [hd.le]
  have e1 : EqOn e c (Icc p q) := fun t ht => if_pos ht.2
  have e2 : EqOn e (d ∘ fun t => t - q + p') (Icc q (q + (q' - p'))) := by
    intro t ht
    rcases ht.1.eq_or_lt with h | h
    · subst h
      simp only [he, le_refl, if_true, Function.comp_apply]
      rw [hc.finish, show q - q + p' = p' by ring, hd.start]
    · exact if_neg (not_le.2 h)
  have hmaps : ∀ t ∈ Icc q (q + (q' - p')), t - q + p' ∈ Icc p' q' := fun t ht =>
    ⟨by linarith [ht.1], by linarith [ht.2]⟩
  refine ⟨by linarith, e, p, q + (q' - p'), ⟨hc.le.trans hr, ?_, fun t ht => ?_, ?_, ?_⟩, ?_⟩
  · rw [← Icc_union_Icc_eq_Icc hc.le hr]
    exact (hc.continuousOn.congr e1).union_of_isClosed
      ((hd.continuousOn.comp (by fun_prop) hmaps).congr e2) isClosed_Icc isClosed_Icc
  · rcases le_total t q with h | h
    · rw [e1 ⟨ht.1, h⟩]; exact hc.mem t ⟨ht.1, h⟩
    · rw [e2 ⟨h, ht.2⟩]; exact hd.mem _ (hmaps t ⟨h, ht.2⟩)
  · rw [e1 (left_mem_Icc.2 hc.le)]; exact hc.start
  · rw [e2 (right_mem_Icc.2 hr)]
    simp only [Function.comp_apply]
    rw [show q + (q' - p') - q + p' = q' by ring]; exact hd.finish
  · have h1 := eVariationOn.Icc_add_Icc e (s := univ) hc.le hr (mem_univ _)
    simp only [univ_inter] at h1
    rw [← h1, eVariationOn.congr e1, eVariationOn.congr e2, ENNReal.ofReal_add h0 h0']
    refine add_le_add hv ?_
    rw [eVariationOn.comp_eq_of_monotoneOn]
    · refine (eVariationOn.mono d ?_).trans hv'
      rintro _ ⟨t, ht, rfl⟩
      exact hmaps t ht
    · intro s _ t _ hst; simp only; linarith

/-- A differentiable curve on the ellipsoid. -/
lemma of_deriv {c c' : ℝ → Space} {L L' : ℝ → ℝ} {p q : ℝ} (hpq : p ≤ q)
    (hc : ∀ t ∈ Icc p q, HasDerivAt c (c' t) t) (hL : ∀ t ∈ Icc p q, HasDerivAt L (L' t) t)
    (h : ∀ t ∈ Icc p q, ‖c' t‖ ≤ L' t) (hm : ∀ t ∈ Icc p q, c t ∈ ellipsoid f)
    (hl : L q - L p ≤ l) : Linked f (c p) (c q) l := by
  have h1 := eVariationOn_le_of_deriv hpq hc hL h
  have h2 : 0 ≤ L q - L p := by
    have hmono : MonotoneOn L (Icc p q) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc p q)
        (fun t ht => (hL t ht).continuousAt.continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
      · rw [interior_Icc] at ht
        exact (hL t ⟨ht.1.le, ht.2.le⟩).differentiableAt.differentiableWithinAt
      · rw [interior_Icc] at ht
        rw [(hL t ⟨ht.1.le, ht.2.le⟩).deriv]
        exact (norm_nonneg _).trans (h t ⟨ht.1.le, ht.2.le⟩)
    linarith [hmono (left_mem_Icc.2 hpq) (right_mem_Icc.2 hpq) hpq]
  exact ⟨h2.trans hl, c, p, q, ⟨hpq, fun t ht => (hc t ht).continuousAt.continuousWithinAt, hm, rfl,
    rfl⟩, h1.trans (ENNReal.ofReal_le_ofReal hl)⟩

/-- A segment of a geodesic. -/
lemma geodesic (g : Geodesic) (hf : f < 1) (u v : ℝ) :
    Linked f (g.point f u) (g.point f v) |g.length f v - g.length f u| := by
  have key : ∀ {u v : ℝ}, u ≤ v →
      Linked f (g.point f u) (g.point f v) (g.length f v - g.length f u) := fun {u v} h =>
    of_deriv h (fun t _ => (g.hasStrictDerivAt_point t).hasDerivAt)
      (fun t _ => hasDerivAt_len t) (fun t _ => (g.norm_velocity hf t).le)
      (fun t _ => g.point_mem hf t) le_rfl
  rcases le_total u v with h | h
  · exact (key h).mono (le_abs_self _)
  · exact (key h).symm.mono (by rw [← neg_sub]; exact neg_le_abs _)

/-- A segment of a ray. -/
lemma ray {β l₀ : ℝ} (hf : f < 1) (α u v : ℝ) :
    Linked f (ray f β l₀ α u) (ray f β l₀ α v) |reach (ecc f) β α v - reach (ecc f) β α u| := by
  have key : ∀ {u v : ℝ}, u ≤ v → Linked f (Crossings.ray f β l₀ α u) (Crossings.ray f β l₀ α v)
      (reach (ecc f) β α v - reach (ecc f) β α u) := fun {u v} h =>
    of_deriv (c := fun t => Crossings.ray f β l₀ α t) (L := reach (ecc f) β α) h
      (fun t _ => hasDerivAt_ray hf (hasDerivAt_const t α) (hasDerivAt_id' t))
      (fun t _ => hasDerivAt_reach_arc t) (fun t _ => by
        have h1 := norm_sq_rayRate (β := β) (l := l₀) hf α t 0 1
        have h2 := vel_pos (β := β) (α := α) (τ := t) (ecc_lt_one hf)
        refine le_of_sq_le_sq (le_of_eq ?_) h2.le
        rw [h1]; ring)
      (fun t _ => ray_mem hf α t) le_rfl
  rcases le_total u v with h | h
  · exact (key h).mono (le_abs_self _)
  · exact (key h).symm.mono (by rw [← neg_sub]; exact neg_le_abs _)

end Linked

end Crossings
