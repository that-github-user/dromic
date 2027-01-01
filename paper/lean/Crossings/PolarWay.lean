import Crossings.North

/-!
# The way over a pole

A meridian leads from one latitude over the pole to another one. This file computes where such a way ceases
to be a shortest path, and which of all these ways is the shortest one. It leads from a latitude `z` over the
pole to the same latitude, and `z` satisfies `tan z = -e ∫ dx / (1 + w)` with the integral from `z` to the
pole.
-/

open Real Set Filter Topology intervalIntegral

namespace Crossings

section polar

variable {e x y z u v : ℝ}

/-- The speed on a meridian at the reduced latitude `x`. -/
noncomputable def mer (e x : ℝ) : ℝ := √(1 - e * cos x ^ 2)

/-- The length of the meridian from the latitude `x` to the pole. -/
noncomputable def up (e x : ℝ) : ℝ := ∫ t in x..(π / 2), mer e t

/-- A way over the pole from the latitude `x` to the latitude `y` is a shortest path as long as the shares of
both latitudes have a positive sum. -/
noncomputable def share (e x : ℝ) : ℝ := tan x + e * ∫ t in x..(π / 2), 1 / (1 + mer e t)

lemma mer_root_pos (he : e < 1) (x : ℝ) : 0 < 1 - e * cos x ^ 2 := by
  have h1 := cos_sq_le_one x
  have h2 := sq_nonneg (cos x)
  rcases le_total 0 e with h | h <;> nlinarith

lemma mer_pos (he : e < 1) (x : ℝ) : 0 < mer e x := sqrt_pos.2 (mer_root_pos he x)

lemma mer_sq (he : e < 1) (x : ℝ) : mer e x ^ 2 = 1 - e * cos x ^ 2 := sq_sqrt (mer_root_pos he x).le

lemma continuous_mer : Continuous (mer e) := by unfold mer; fun_prop

lemma continuous_mer_inv : Continuous fun x => 1 / (1 + mer e x) :=
  continuous_const.div (continuous_const.add continuous_mer) fun x => by
    have : 0 ≤ mer e x := sqrt_nonneg _
    positivity

lemma mer_neg (x : ℝ) : mer e (-x) = mer e x := by unfold mer; rw [cos_neg]

lemma mer_pi_sub (x : ℝ) : mer e (π - x) = mer e x := by unfold mer; rw [cos_pi_sub, neg_sq]

lemma hasDerivAt_left {h : ℝ → ℝ} (hc : Continuous h) (c x : ℝ) :
    HasDerivAt (fun x => ∫ t in x..c, h t) (-h x) x :=
  intervalIntegral.integral_hasDerivAt_left (hc.intervalIntegrable _ _)
    (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt

lemma hasDerivAt_up (x : ℝ) : HasDerivAt (up e) (-mer e x) x := hasDerivAt_left continuous_mer _ x

lemma hasDerivAt_share (he : e < 1) (hx : x ∈ Ioo (-(π / 2)) (π / 2)) :
    HasDerivAt (share e) (mer e x / cos x ^ 2) x := by
  have hc : 0 < cos x := cos_pos_of_mem_Ioo hx
  refine ((hasDerivAt_tan hc.ne').fun_add
    ((hasDerivAt_left continuous_mer_inv (π / 2) x).const_mul e)).congr_deriv ?_
  have h1 := mer_sq he x
  have h2 := mer_pos he x
  field_simp
  linear_combination -h1

lemma strictMonoOn_share (he : e < 1) : StrictMonoOn (share e) (Ioo (-(π / 2)) (π / 2)) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioo _ _)
    (fun x hx => (hasDerivAt_share he hx).continuousAt.continuousWithinAt) fun x hx => ?_
  rw [interior_Ioo] at hx
  rw [(hasDerivAt_share he hx).deriv]
  exact div_pos (mer_pos he x) (pow_pos (cos_pos_of_mem_Ioo hx) 2)

lemma strictAnti_up (he : e < 1) : StrictAnti (up e) :=
  strictAnti_of_hasDerivAt_neg hasDerivAt_up fun x => neg_neg_of_pos (mer_pos he x)

/-- An even function between opposite places. -/
lemma integral_mirror {h : ℝ → ℝ} (hc : Continuous h) (hn : ∀ x, h (-x) = h x) (x c : ℝ) :
    ∫ t in (-x)..c, h t = 2 * (∫ t in (0 : ℝ)..c, h t) - ∫ t in x..c, h t := by
  have h1 := intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable (-x) 0)
    (hc.intervalIntegrable (μ := MeasureTheory.volume) 0 c)
  have h2 := intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable 0 x)
    (hc.intervalIntegrable (μ := MeasureTheory.volume) x c)
  have h3 : ∫ t in (-x)..0, h t = ∫ t in (0 : ℝ)..x, h t := by
    have := intervalIntegral.integral_comp_neg (a := 0) (b := x) h
    rw [neg_zero] at this
    rw [← this]; simp only [hn]
  linarith

lemma up_neg (x : ℝ) : up e (-x) = 2 * up e 0 - up e x := integral_mirror continuous_mer mer_neg x _

lemma share_neg (x : ℝ) : share e (-x) = 2 * share e 0 - share e x := by
  unfold share
  rw [integral_mirror continuous_mer_inv (fun x => by rw [mer_neg]) x, tan_neg, tan_zero]; ring

/-- **The shortest way over the pole.** If a way over the pole from the latitude `u` to the latitude `v` is
long enough to contain a cut point, it is at least as long as the way from `z` to `z`. -/
theorem two_latitudes (he : e < 1) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share e z = 0)
    (hu : u ∈ Ioo (-(π / 2)) (π / 2)) (hv : v ∈ Ioo (-(π / 2)) (π / 2)) (h : share e u + share e v ≤ 0) :
    2 * up e z ≤ up e u + up e v := by
  wlog huv : v ≤ u generalizing u v
  · linarith [this hv hu (by linarith) (le_of_not_ge huv)]
  have hpi := pi_pos
  have anti := (strictAnti_up he).antitone
  -- The function `G` has its smallest value at `z`
  set G : ℝ → ℝ := fun x => up e x + cos z ^ 2 * share e x with hG
  have dG : ∀ {x}, x ∈ Ioo (-(π / 2)) (π / 2) →
      HasDerivAt G (-mer e x + cos z ^ 2 * (mer e x / cos x ^ 2)) x := fun hx =>
    (hasDerivAt_up _).fun_add ((hasDerivAt_share he hx).const_mul _)
  have rate : ∀ {x}, x ∈ Ioo (-(π / 2)) (π / 2) → -mer e x + cos z ^ 2 * (mer e x / cos x ^ 2) =
      mer e x * (cos z ^ 2 - cos x ^ 2) / cos x ^ 2 := fun {x} hx => by
    have : 0 < cos x := cos_pos_of_mem_Ioo hx
    field_simp; ring
  have cz : 0 < cos z := cos_pos_of_mem_Ioo ⟨by linarith [hz.1], hz.2⟩
  have left : AntitoneOn G (Icc (-z) z) := by
    have sub : ∀ x ∈ Icc (-z) z, x ∈ Ioo (-(π / 2)) (π / 2) := fun x hx =>
      ⟨by linarith [hx.1, hz.2], by linarith [hx.2, hz.2]⟩
    refine antitoneOn_of_deriv_nonpos (convex_Icc _ _)
      (fun x hx => (dG (sub x hx)).continuousAt.continuousWithinAt)
      (fun x hx => (dG (sub x (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx' := interior_subset hx
    rw [(dG (sub x hx')).deriv, rate (sub x hx')]
    have h1 : cos z ≤ cos x := by
      rw [← cos_abs x]
      exact cos_le_cos_of_nonneg_of_le_pi (abs_nonneg _) (by linarith [hz.2]) (abs_le.2 hx')
    exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (mer_pos he x).le
      (by nlinarith)) (sq_nonneg _)
  have right : MonotoneOn G (Ico z (π / 2)) := by
    have sub : ∀ x ∈ Ico z (π / 2), x ∈ Ioo (-(π / 2)) (π / 2) := fun x hx =>
      ⟨by linarith [hx.1, hz.1], hx.2⟩
    refine monotoneOn_of_deriv_nonneg (convex_Ico _ _)
      (fun x hx => (dG (sub x hx)).continuousAt.continuousWithinAt)
      (fun x hx => (dG (sub x (interior_subset hx))).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx' := interior_subset hx
    rw [(dG (sub x hx')).deriv, rate (sub x hx')]
    have h1 : cos x ≤ cos z := cos_le_cos_of_nonneg_of_le_pi hz.1.le (by linarith [hx'.2]) hx'.1
    have h2 : 0 < cos x := cos_pos_of_mem_Ioo (sub x hx')
    exact div_nonneg (mul_nonneg (mer_pos he x).le (by nlinarith)) (sq_nonneg _)
  have zl : z ∈ Icc (-z) z := ⟨by linarith [hz.1], le_rfl⟩
  have zr : z ∈ Ico z (π / 2) := ⟨le_rfl, hz.2⟩
  have low : ∀ {x}, -z ≤ x → x < π / 2 → G z ≤ G x := fun {x} h1 h2 => by
    rcases le_total x z with h3 | h3
    · exact left ⟨h1, h3⟩ zl h3
    · exact right zr ⟨h3, h2⟩ h3
  have Gz : G z = up e z := by simp only [hG, h0, mul_zero, add_zero]
  have cz2 : 0 < cos z ^ 2 := by positivity
  rcases le_or_gt (-z) v with h1 | h1
  · have k1 := low h1 hv.2
    have k2 := low (h1.trans huv) hu.2
    rw [Gz] at k1 k2
    simp only [hG] at k1 k2
    nlinarith
  · -- The latitude `v` in the other hemisphere
    have k1 := up_neg (e := e) (-v)
    have k2 := share_neg (e := e) (-v)
    rw [neg_neg] at k1 k2
    have k3 := anti hz.1.le
    rcases le_or_gt u (-v) with h2 | h2
    · linarith [anti h2]
    · have k4 := right ⟨by linarith, by linarith [hv.1]⟩ ⟨by linarith, hu.2⟩ h2.le
      have k5 := low (x := 0) (by linarith [hz.1]) (by linarith)
      rw [Gz] at k5
      simp only [hG] at k4 k5
      nlinarith

/-- **The latitude `z`.** -/
theorem exists_latitude (he : e < 0) : ∃ z ∈ Ioo 0 (π / 2), share e z = 0 := by
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  set M := -e * (π / 2) + 1 with hM
  have M0 : 0 < M := by have := mul_pos (neg_pos.2 he) (_root_.half_pos hpi); linarith
  have x0 : 0 < arctan M := arctan_pos.2 M0
  have x1 := arctan_lt_pi_div_two M
  have bound : ∀ {x}, 0 ≤ x → x ≤ π / 2 → 0 ≤ (∫ t in x..(π / 2), 1 / (1 + mer e t)) ∧
      (∫ t in x..(π / 2), 1 / (1 + mer e t)) ≤ π / 2 := fun {x} h1 h2 => by
    constructor
    · refine intervalIntegral.integral_nonneg h2 fun t _ => ?_
      have := mer_pos he1 t
      positivity
    · have := intervalIntegral.integral_mono_on h2
        ((continuous_mer_inv (e := e)).intervalIntegrable (μ := MeasureTheory.volume) x (π / 2))
        (continuous_const.intervalIntegrable (μ := MeasureTheory.volume) x (π / 2)) (g := fun _ => (1 : ℝ))
        fun t _ => (div_le_one (by have := mer_pos he1 t; positivity)).2 (by linarith [mer_pos he1 t])
      rw [intervalIntegral.integral_const, smul_eq_mul, mul_one] at this
      linarith
  have h0 : share e 0 ≤ 0 := by
    unfold share
    rw [tan_zero, zero_add]
    exact mul_nonpos_of_nonpos_of_nonneg he.le (bound le_rfl (by linarith)).1
  have h1 : 0 < share e (arctan M) := by
    unfold share
    rw [tan_arctan]
    have := (bound x0.le x1.le).2
    nlinarith
  have hc : ContinuousOn (share e) (Icc 0 (arctan M)) := fun x hx =>
    (hasDerivAt_share he1 ⟨by linarith [hx.1], by linarith [hx.2]⟩).continuousAt.continuousWithinAt
  obtain ⟨z, hz, hz0⟩ := intermediate_value_Icc x0.le hc ⟨h0, h1.le⟩
  refine ⟨z, ⟨hz.1.lt_of_ne fun h => ?_, by linarith [hz.2]⟩, hz0⟩
  -- At the equator the number is negative
  rw [← h] at hz0
  unfold share at hz0
  rw [tan_zero, zero_add] at hz0
  have h2 : 0 < ∫ t in (0 : ℝ)..(π / 2), 1 / (1 + mer e t) :=
    intervalIntegral.intervalIntegral_pos_of_pos_on (continuous_mer_inv.intervalIntegrable _ _)
      (fun t _ => by have := mer_pos he1 t; positivity) (by linarith)
  nlinarith

lemma latitude_unique (he : e < 1) (hz : z ∈ Ioo 0 (π / 2)) (hy : y ∈ Ioo 0 (π / 2)) (h1 : share e z = 0)
    (h2 : share e y = 0) : z = y :=
  (strictMonoOn_share he).injOn ⟨by linarith [hz.1, pi_pos], hz.2⟩ ⟨by linarith [hy.1, pi_pos], hy.2⟩
    (h1.trans h2.symm)

end polar

end Crossings
