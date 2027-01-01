import Mathlib.Analysis.Calculus.ParametricIntervalIntegral
import Mathlib.Analysis.Calculus.FDeriv.Partial
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Integral.DominatedConvergence

/-!
# Integrals that depend on a parameter

The derivative of an integral whose integrand and whose upper limit both depend on a parameter.
-/

open Set Filter Topology MeasureTheory intervalIntegral

namespace Crossings

variable {φ φ' : ℝ → ℝ → ℝ}

/-- The derivative with respect to a parameter of the integrand. -/
theorem hasDerivAt_integral_param (hφ : Continuous fun p : ℝ × ℝ => φ p.1 p.2)
    (hφ' : Continuous fun p : ℝ × ℝ => φ' p.1 p.2)
    (h : ∀ a t, HasDerivAt (fun a => φ a t) (φ' a t) a) (u v a : ℝ) :
    HasDerivAt (fun a => ∫ t in u..v, φ a t) (∫ t in u..v, φ' a t) a := by
  have hs : ∀ a, Continuous fun t => φ a t := fun a =>
    hφ.comp (continuous_const.prodMk continuous_id : Continuous fun t : ℝ => (a, t))
  have hs' : ∀ a, Continuous fun t => φ' a t := fun a =>
    hφ'.comp (continuous_const.prodMk continuous_id : Continuous fun t : ℝ => (a, t))
  obtain ⟨K, hK⟩ := ((isCompact_closedBall a 1).prod (isCompact_uIcc (a := u) (b := v))).exists_bound_of_continuousOn
    hφ'.continuousOn
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun _ => K)
    (Metric.ball_mem_nhds a one_pos)
    (Eventually.of_forall fun x => (hs x).aestronglyMeasurable) ((hs a).intervalIntegrable _ _)
    (hs' a).aestronglyMeasurable (Eventually.of_forall fun t ht x hx => ?_)
    (continuous_const.intervalIntegrable _ _) (Eventually.of_forall fun t _ x _ => h x t)).2
  exact hK (x, t) ⟨Metric.ball_subset_closedBall hx, uIoc_subset_uIcc ht⟩

/-- The derivative if the upper limit moves as well. -/
theorem hasDerivAt_integral_moving (hφ : Continuous fun p : ℝ × ℝ => φ p.1 p.2)
    (hφ' : Continuous fun p : ℝ × ℝ => φ' p.1 p.2)
    (h : ∀ a t, HasDerivAt (fun a => φ a t) (φ' a t) a) {A σ : ℝ → ℝ} {A' σ' x : ℝ}
    (hA : HasDerivAt A A' x) (hσ : HasDerivAt σ σ' x) :
    HasDerivAt (fun x => ∫ t in (0 : ℝ)..σ x, φ (A x) t)
      ((∫ t in (0 : ℝ)..σ x, φ' (A x) t) * A' + φ (A x) (σ x) * σ') x := by
  have hs : ∀ a, Continuous fun t => φ a t := fun a =>
    hφ.comp (continuous_const.prodMk continuous_id : Continuous fun t : ℝ => (a, t))
  have key := hasStrictFDerivAt_uncurry_coprod (𝕜 := ℝ) (u := (A x, σ x))
    (f := fun a s => ∫ t in (0 : ℝ)..s, φ a t)
    (f₁ := fun a s => ContinuousLinearMap.toSpanSingleton ℝ (∫ t in (0 : ℝ)..s, φ' a t))
    (f₂ := fun a s => ContinuousLinearMap.toSpanSingleton ℝ (φ a s))
    (Eventually.of_forall fun p => (hasDerivAt_integral_param hφ hφ' h 0 p.2 p.1).hasFDerivAt)
    (Eventually.of_forall fun p => ((integral_hasStrictDerivAt_right ((hs p.1).intervalIntegrable _ _)
      ((hs p.1).stronglyMeasurableAtFilter _ _) (hs p.1).continuousAt).hasDerivAt).hasFDerivAt)
    (by
      have : Continuous fun p : ℝ × ℝ => ∫ t in (0 : ℝ)..p.2, φ' p.1 t :=
        continuous_parametric_intervalIntegral_of_continuous (f := fun (p : ℝ × ℝ) t => φ' p.1 t)
          (hφ'.comp ((continuous_fst.comp continuous_fst).prodMk continuous_snd)) continuous_snd
      exact ((ContinuousLinearMap.toSpanSingletonCLE (𝕜 := ℝ) (E := ℝ)).continuous.comp
        this).continuousAt)
    (((ContinuousLinearMap.toSpanSingletonCLE (𝕜 := ℝ) (E := ℝ)).continuous.comp hφ).continuousAt)
  have h2 : HasDerivAt (fun x => (A x, σ x)) (A', σ') x := by
    simpa using (HasFDerivAt.prodMk hA.hasFDerivAt hσ.hasFDerivAt).hasDerivAt
  have := HasFDerivAt.comp_hasDerivAt x (f := fun x => (A x, σ x)) key.hasFDerivAt h2
  refine this.congr_deriv ?_
  simp [mul_comm, Function.HasUncurry.uncurry]

end Crossings
