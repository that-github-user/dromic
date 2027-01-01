import Crossings.Calibration

/-!
# The lower bound for whole curves
-/

open Real Set Filter Topology MeasureTheory

namespace Crossings

/-! ### From neighboring points to curves -/

/-- If a kind of distance `N` between neighboring points is not larger than the chord, up to a factor
close to `1`, then it is not larger than the length of a curve. -/
theorem le_of_local {T : Set Space} {N : Space → Space → ℝ} (h0 : ∀ x ∈ T, N x x = 0)
    (htri : ∀ x y z, N x z ≤ N x y + N y z)
    (hloc : ∀ η > 0, ∃ ρ > 0, ∀ x ∈ T, ∀ y ∈ T, ‖x - y‖ < ρ → N x y ≤ (1 + η) * ‖x - y‖)
    {c : ℝ → Space} {p q l : ℝ} (hpq : p ≤ q) (hc : ContinuousOn c (Icc p q))
    (hT : ∀ t ∈ Icc p q, c t ∈ T) (hl : 0 ≤ l) (hv : eVariationOn c (Icc p q) ≤ ENNReal.ofReal l) :
    N (c p) (c q) ≤ l := by
  have key : ∀ η > 0, N (c p) (c q) ≤ (1 + η) * l := by
    intro η hη
    obtain ⟨ρ, hρ, h⟩ := hloc η hη
    obtain ⟨δ, hδ, hu⟩ := Metric.uniformContinuousOn_iff.1
      (isCompact_Icc.uniformContinuousOn_of_continuous hc) ρ hρ
    obtain ⟨n, hn⟩ := exists_nat_gt ((q - p) / δ)
    have hn0 : (0 : ℝ) < n := lt_of_le_of_lt (div_nonneg (by linarith) hδ.le) hn
    rw [div_lt_iff₀ hδ] at hn
    -- A fine partition
    set u : ℕ → ℝ := fun i => p + (min i n : ℕ) * ((q - p) / n) with hudef
    have hstep : 0 ≤ (q - p) / n := div_nonneg (by linarith) hn0.le
    have hmono : Monotone u := fun i j hij => by
      have : ((min i n : ℕ) : ℝ) ≤ (min j n : ℕ) := by exact_mod_cast min_le_min_right n hij
      simp only [hudef]
      nlinarith
    have hmem : ∀ i, u i ∈ Icc p q := fun i => by
      have h1 : ((min i n : ℕ) : ℝ) ≤ n := by exact_mod_cast min_le_right i n
      have h2 : (0 : ℝ) ≤ (min i n : ℕ) := Nat.cast_nonneg _
      have h3 : (n : ℝ) * ((q - p) / n) = q - p := by field_simp
      simp only [hudef]
      constructor
      · nlinarith
      · nlinarith
    have hnear : ∀ i, ‖c (u i) - c (u (i + 1))‖ < ρ := fun i => by
      rw [← dist_eq_norm]
      refine hu _ (hmem i) _ (hmem (i + 1)) ?_
      rw [dist_comm, Real.dist_eq, abs_of_nonneg (by linarith [hmono (Nat.le_succ i)])]
      have h1 : ((min (i + 1) n : ℕ) : ℝ) ≤ (min i n : ℕ) + 1 := by
        exact_mod_cast (by omega : min (i + 1) n ≤ min i n + 1)
      have h2 : (q - p) / n < δ := by rw [div_lt_iff₀ hn0]; linarith
      simp only [hudef]
      nlinarith
    -- The sum over the partition
    have hsum : ∀ k, N (c (u 0)) (c (u k)) ≤
        ∑ i ∈ Finset.range k, (1 + η) * ‖c (u i) - c (u (i + 1))‖ := by
      intro k
      induction k with
      | zero => simp [h0 _ (hT _ (hmem 0))]
      | succ k ih =>
        rw [Finset.sum_range_succ]
        exact (htri _ (c (u k)) _).trans (add_le_add ih
          (h _ (hT _ (hmem k)) _ (hT _ (hmem (k + 1))) (hnear k)))
    have h1 : u 0 = p := by simp [hudef]
    have h2 : u n = q := by simp only [hudef, min_self]; field_simp; ring
    have h3 := hsum n
    rw [h1, h2, ← Finset.mul_sum] at h3
    have h4 : ∑ i ∈ Finset.range n, ‖c (u i) - c (u (i + 1))‖ ≤ l := by
      have h5 := (eVariationOn.sum_le (f := c) (n := n) hmono hmem).trans hv
      have h6 : ∑ i ∈ Finset.range n, edist (c (u (i + 1))) (c (u i)) =
          ENNReal.ofReal (∑ i ∈ Finset.range n, ‖c (u i) - c (u (i + 1))‖) := by
        rw [ENNReal.ofReal_sum_of_nonneg fun i _ => norm_nonneg _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [edist_dist, dist_comm, dist_eq_norm]
      rw [h6] at h5
      exact (ENNReal.ofReal_le_ofReal_iff hl).1 h5
    exact h3.trans (mul_le_mul_of_nonneg_left h4 (by linarith))
  refine le_of_forall_pos_le_add fun ε hε => ?_
  have h1 := key (ε / (l + 1)) (by positivity)
  have h2 : ε / (l + 1) * l ≤ ε := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (by linarith)]; nlinarith
  linarith

/-- **Calibration.** A curve that stays in the belt where the distance from the axis is at least `S`. -/
theorem calibration {f S : ℝ} (hf : f < 1) (hS : 0 ≤ S) (hS1 : S ≤ 1) {c : ℝ → Space} {p q l : ℝ}
    (hpq : p ≤ q) (hc : ContinuousOn c (Icc p q)) (hm : ∀ t ∈ Icc p q, c t ∈ ellipsoid f)
    (hT : ∀ t ∈ Icc p q, S ≤ cos (lat f (c t))) (hl : 0 ≤ l)
    (hv : eVariationOn c (Icc p q) ≤ ENNReal.ofReal l) :
    S * apart (c p) (c q) +
      |action (ecc f) S (lat f (c q)) - action (ecc f) S (lat f (c p))| ≤ l := by
  refine le_of_local (T := {x | x ∈ ellipsoid f ∧ S ≤ cos (lat f x)})
    (N := fun x y => S * apart x y + |action (ecc f) S (lat f y) - action (ecc f) S (lat f x)|)
    (fun x hx => ?_) (fun x y z => ?_) (fun η hη => ?_) hpq hc (fun t ht => ⟨hm t ht, hT t ht⟩) hl hv
  · rw [sub_self, abs_zero, add_zero]
    rcases hS.eq_or_lt with h | h
    · rw [← h, zero_mul]
    · have h1 : hor x ≠ 0 := fun h2 => by
        have := norm_hor hx.1
        rw [h2, norm_zero] at this
        linarith [hx.2]
      rw [apart, InnerProductGeometry.angle_self h1, mul_zero]
  · have h1 := mul_le_mul_of_nonneg_left (apart_triangle x y z) hS
    have h2 := abs_sub_le (action (ecc f) S (lat f z)) (action (ecc f) S (lat f y))
      (action (ecc f) S (lat f x))
    linarith
  · obtain ⟨ρ, hρ, h⟩ := local_estimate hf hS hS1 hη
    exact ⟨ρ, hρ, fun x hx y hy hxy => h x hx.1 y hy.1 hx.2 hy.2 hxy⟩

/-- **The lower bound.** For every curve between two points there is a number `S`, the smallest distance
from the axis on the curve, with the following two properties. The curve is at least as long as the
way with Clairaut's constant `S` that turns at the latitude with this distance, on one of both sides
of the equator. For smaller constants it is at least as long as the way without a turn. -/
theorem lower_bound {f : ℝ} (hf : f < 1) {x y : Space} {l : ℝ} (h : Linked f x y l) :
    ∃ S, 0 ≤ S ∧ S ≤ cos (lat f x) ∧ S ≤ cos (lat f y) ∧
      (S * apart x y + (2 * action (ecc f) S (arccos S) -
          (action (ecc f) S (lat f x) + action (ecc f) S (lat f y))) ≤ l ∨
        S * apart x y + (2 * action (ecc f) S (arccos S) +
          (action (ecc f) S (lat f x) + action (ecc f) S (lat f y))) ≤ l) ∧
      ∀ S₁, 0 ≤ S₁ → S₁ ≤ S →
        S₁ * apart x y + |action (ecc f) S₁ (lat f y) - action (ecc f) S₁ (lat f x)| ≤ l := by
  obtain ⟨hl, c, p, q, hc, hv⟩ := h
  have hcos : ContinuousOn (fun t => cos (lat f (c t))) (Icc p q) := by
    have h1 : Continuous fun x : Space => cos (lat f x) := by
      unfold lat
      have : Continuous fun x : Space => x 2 / (1 - f) := by fun_prop
      exact continuous_cos.comp (continuous_arcsin.comp this)
    exact h1.comp_continuousOn hc.continuousOn
  obtain ⟨m, hm, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.2 hc.le) hcos
  have hmin' : ∀ t ∈ Icc p q, cos (lat f (c m)) ≤ cos (lat f (c t)) := fun t ht => hmin ht
  set S := cos (lat f (c m)) with hSdef
  have hS0 : 0 ≤ S := cos_lat_nonneg _
  have hS1 : S ≤ 1 := cos_le_one _
  have hpI : p ∈ Icc p q := left_mem_Icc.2 hc.le
  have hqI : q ∈ Icc p q := right_mem_Icc.2 hc.le
  have hx := hmin' p hpI
  have hy := hmin' q hqI
  rw [hc.start] at hx
  rw [hc.finish] at hy
  refine ⟨S, hS0, hx, hy, ?_, fun S₁ h0 h1 => ?_⟩
  · -- The curve up to the point with the smallest distance from the axis, and from there on
    have hsplit := eVariationOn.Icc_add_Icc c (s := univ) hm.1 hm.2 (mem_univ _)
    simp only [univ_inter] at hsplit
    have hfin := ne_top_of_le_ne_top ENNReal.ofReal_ne_top hv
    have hf1' : eVariationOn c (Icc p m) ≠ ⊤ :=
      ne_top_of_le_ne_top hfin (eVariationOn.mono c (Icc_subset_Icc_right hm.2))
    have hf2' : eVariationOn c (Icc m q) ≠ ⊤ :=
      ne_top_of_le_ne_top hfin (eVariationOn.mono c (Icc_subset_Icc_left hm.1))
    have c1 := calibration hf hS0 hS1 hm.1 (hc.continuousOn.mono (Icc_subset_Icc_right hm.2))
      (fun t ht => hc.mem t ⟨ht.1, ht.2.trans hm.2⟩) (fun t ht => hmin' t ⟨ht.1, ht.2.trans hm.2⟩)
      ENNReal.toReal_nonneg (le_of_eq (ENNReal.ofReal_toReal hf1').symm)
    have c2 := calibration hf hS0 hS1 hm.2 (hc.continuousOn.mono (Icc_subset_Icc_left hm.1))
      (fun t ht => hc.mem t ⟨hm.1.trans ht.1, ht.2⟩) (fun t ht => hmin' t ⟨hm.1.trans ht.1, ht.2⟩)
      ENNReal.toReal_nonneg (le_of_eq (ENNReal.ofReal_toReal hf2').symm)
    have hadd : (eVariationOn c (Icc p m)).toReal + (eVariationOn c (Icc m q)).toReal ≤ l := by
      rw [← ENNReal.toReal_add hf1' hf2', hsplit]
      exact ENNReal.toReal_le_of_le_ofReal hl hv
    rw [hc.start] at c1
    rw [hc.finish] at c2
    have htri := mul_le_mul_of_nonneg_left (apart_triangle x (c m) y) hS0
    -- The latitude there is `arccos S` or its opposite
    have hlat : lat f (c m) = arccos S ∨ lat f (c m) = -arccos S := by
      have h1 := lat_mem (f := f) (c m)
      rcases le_total 0 (lat f (c m)) with h | h
      · left; rw [hSdef, arccos_cos h (by linarith [h1.2, pi_pos])]
      · right
        rw [hSdef, ← cos_neg, arccos_cos (by linarith) (by linarith [h1.1, pi_pos]), neg_neg]
    rcases hlat with h | h
    · left
      rw [h] at c1 c2
      have a1 := le_abs_self (action (ecc f) S (arccos S) - action (ecc f) S (lat f x))
      have a2 := neg_le_abs (action (ecc f) S (lat f y) - action (ecc f) S (arccos S))
      linarith
    · right
      rw [h, action_neg] at c1 c2
      have a1 := neg_le_abs (-action (ecc f) S (arccos S) - action (ecc f) S (lat f x))
      have a2 := le_abs_self (action (ecc f) S (lat f y) - -action (ecc f) S (arccos S))
      linarith
  · have := calibration hf h0 (h1.trans hS1) hc.le hc.continuousOn hc.mem
      (fun t ht => h1.trans (hmin' t ht)) hl hv
    rwa [hc.start, hc.finish] at this

end Crossings
