import Mathlib.Topology.EMetricSpace.BoundedVariation
import Mathlib.Analysis.Calculus.MeanValue

/-!
# The length of a differentiable curve is its total variation

If `L` is a function whose derivative is the speed of a curve, the supremum of the lengths of all
polygons inscribed in a part of the curve is the difference of `L` between its ends.
-/

open Set Filter Topology Asymptotics

namespace Crossings

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c c' : ℝ → E} {L : ℝ → ℝ}

/-- A chord is not longer than the curve. -/
lemma norm_sub_le_length (hc : ∀ t, HasDerivAt c (c' t) t) (hL : ∀ t, HasDerivAt L ‖c' t‖ t)
    {x y : ℝ} (h : x ≤ y) : ‖c y - c x‖ ≤ L y - L x :=
  image_norm_le_of_norm_deriv_right_le_deriv_boundary (f := fun t => c t - c x) (f' := c')
    (B := fun t => L t - L x) (B' := fun t => ‖c' t‖)
    (fun t _ => ((hc t).sub_const _).continuousAt.continuousWithinAt)
    (fun t _ => ((hc t).sub_const _).hasDerivWithinAt) (by simp) (fun t => (hL t).sub_const _)
    (fun _ _ => le_rfl) ⟨h, le_rfl⟩

/-- **Length and total variation.** -/
theorem eVariationOn_eq_length (hc : ∀ t, HasDerivAt c (c' t) t)
    (hL : ∀ t, HasDerivAt L ‖c' t‖ t) {u v : ℝ} (huv : u ≤ v) :
    eVariationOn c (Icc u v) = ENNReal.ofReal (L v - L u) := by
  have mono : Monotone L := fun x y h => by
    have := norm_sub_le_length hc hL h
    linarith [norm_nonneg (c y - c x)]
  -- An inscribed polygon is not longer than the curve
  have upper : ∀ {x y : ℝ}, x ≤ y → eVariationOn c (Icc x y) ≤ ENNReal.ofReal (L y - L x) := by
    intro x y h
    refine iSup_le fun ⟨n, p, hp, hmem⟩ => ?_
    calc ∑ i ∈ Finset.range n, edist (c (p (i + 1))) (c (p i))
        ≤ ∑ i ∈ Finset.range n, ENNReal.ofReal (L (p (i + 1)) - L (p i)) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [edist_dist, dist_eq_norm]
          exact ENNReal.ofReal_le_ofReal (norm_sub_le_length hc hL (hp (Nat.le_succ i)))
      _ = ENNReal.ofReal (∑ i ∈ Finset.range n, (L (p (i + 1)) - L (p i))) :=
          (ENNReal.ofReal_sum_of_nonneg fun i _ => sub_nonneg.2 (mono (hp (Nat.le_succ i)))).symm
      _ = ENNReal.ofReal (L (p n) - L (p 0)) := by rw [Finset.sum_range_sub fun i => L (p i)]
      _ ≤ _ := ENNReal.ofReal_le_ofReal (by linarith [mono (hmem n).2, mono (hmem 0).1])
  have fin : ∀ {x y : ℝ}, x ≤ y → eVariationOn c (Icc x y) ≠ ⊤ := fun h =>
    ne_top_of_le_ne_top ENNReal.ofReal_ne_top (upper h)
  -- The difference `F` of both numbers has the derivative 0
  set F : ℝ → ℝ := fun t => L t - L u - (eVariationOn c (Icc u t)).toReal with hFdef
  have step : ∀ {x y : ℝ}, u ≤ x → x ≤ y →
      F y - F x = L y - L x - (eVariationOn c (Icc x y)).toReal := by
    intro x y hx hxy
    have := eVariationOn.Icc_add_Icc c (s := univ) hx hxy (mem_univ _)
    simp only [univ_inter] at this
    simp only [hFdef]
    rw [← this, ENNReal.toReal_add (fin hx) (fin hxy)]; ring
  have bounds : ∀ {x y : ℝ}, u ≤ x → x ≤ y →
      0 ≤ F y - F x ∧ F y - F x ≤ L y - L x - ‖c y - c x‖ := by
    intro x y hx hxy
    rw [step hx hxy]
    constructor
    · have := ENNReal.toReal_mono ENNReal.ofReal_ne_top (upper hxy)
      rw [ENNReal.toReal_ofReal (sub_nonneg.2 (mono hxy))] at this
      linarith
    · have h1 := eVariationOn.edist_le c (s := Icc x y) (right_mem_Icc.2 hxy) (left_mem_Icc.2 hxy)
      rw [edist_dist, dist_eq_norm] at h1
      have := ENNReal.toReal_mono (fin hxy) h1
      rw [ENNReal.toReal_ofReal (norm_nonneg _)] at this
      linarith
  have hF : ∀ x ∈ Ico u v, HasDerivWithinAt F 0 (Ici x) x := by
    intro x hx
    rw [hasDerivWithinAt_iff_isLittleO]
    have h1 : (fun y => c y - c x - (y - x) • c' x) =o[𝓝[≥] x] fun y => y - x :=
      (hasDerivAt_iff_isLittleO.1 (hc x)).mono nhdsWithin_le_nhds
    have h2 : (fun y => L y - L x - (y - x) • ‖c' x‖) =o[𝓝[≥] x] fun y => y - x :=
      (hasDerivAt_iff_isLittleO.1 (hL x)).mono nhdsWithin_le_nhds
    refine IsBigO.trans_isLittleO (IsBigO.of_bound 1 ?_) (h2.norm_left.add h1.norm_left)
    filter_upwards [self_mem_nhdsWithin] with y hy
    have hxy : x ≤ y := hy
    obtain ⟨b1, b2⟩ := bounds hx.1 hxy
    have h3 : ‖(y - x) • c' x‖ - ‖c y - c x‖ ≤ ‖c y - c x - (y - x) • c' x‖ := by
      rw [norm_sub_rev (c y - c x)]; exact norm_sub_norm_le _ _
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.2 hxy)] at h3
    have h4 := le_abs_self (L y - L x - (y - x) • ‖c' x‖)
    rw [smul_zero, sub_zero, Real.norm_eq_abs, abs_of_nonneg b1, one_mul]
    refine le_trans ?_ (le_abs_self _)
    simp only [smul_eq_mul, Real.norm_eq_abs] at *
    linarith
  have hcont : ContinuousOn F (Icc u v) := by
    intro x hx
    -- On both sides `F` changes less than `L`
    have hLc : ContinuousAt L x := (hL x).continuousAt
    refine Metric.continuousWithinAt_iff.2 fun ε hε => ?_
    obtain ⟨d, hd, h⟩ := Metric.continuousAt_iff.1 hLc ε hε
    refine ⟨d, hd, fun {y} hy hdist => ?_⟩
    have h1 := h hdist
    rw [Real.dist_eq] at h1 ⊢
    rcases le_total x y with hxy | hxy
    · obtain ⟨b1, b2⟩ := bounds hx.1 hxy
      rw [abs_of_nonneg b1]
      have := abs_lt.1 h1
      linarith [norm_nonneg (c y - c x)]
    · obtain ⟨b1, b2⟩ := bounds hy.1 hxy
      rw [abs_sub_comm, abs_of_nonneg b1]
      have := abs_lt.1 h1
      linarith [norm_nonneg (c x - c y)]
  have hend := constant_of_has_deriv_right_zero hcont hF v (right_mem_Icc.2 huv)
  have h0 : F u = 0 := by simp [hFdef, eVariationOn.subsingleton]
  rw [h0] at hend
  rw [← ENNReal.ofReal_toReal (fin huv)]
  congr 1
  simp only [hFdef] at hend
  linarith

end Crossings
