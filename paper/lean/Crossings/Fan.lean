import Crossings.Bound
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.FDeriv

/-!
# The rays from a point as coordinates

The azimuth and the arc of a ray from the point `Q` are coordinates on the ellipsoid. This file expresses
them by the longitude and by the latitude, as long as the longitude has changed by at most `π`.
-/

open Real Set Filter Topology intervalIntegral

namespace Crossings

/-! ### Inverse functions of two variables -/

section inverse

variable {f g : ℝ × ℝ → ℝ} {p₀ : ℝ × ℝ} {a b c d : ℝ}

/-- The linear map with the rows `(a, b)` and `(c, d)`. -/
noncomputable def planeMap (a b c d : ℝ) (h : a * d - b * c ≠ 0) : (ℝ × ℝ) ≃L[ℝ] (ℝ × ℝ) :=
  ContinuousLinearEquiv.equivOfInverse
    ((a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
      (c • ContinuousLinearMap.fst ℝ ℝ ℝ + d • ContinuousLinearMap.snd ℝ ℝ ℝ))
    (((a * d - b * c)⁻¹ • (d • ContinuousLinearMap.fst ℝ ℝ ℝ - b • ContinuousLinearMap.snd ℝ ℝ ℝ)).prod
      ((a * d - b * c)⁻¹ • (a • ContinuousLinearMap.snd ℝ ℝ ℝ - c • ContinuousLinearMap.fst ℝ ℝ ℝ)))
    (fun p => by
      have hk := inv_mul_cancel₀ h
      generalize (a * d - b * c)⁻¹ = k at hk ⊢
      ext
      · simp; linear_combination p.1 * hk
      · simp; linear_combination p.2 * hk)
    (fun p => by
      have hk := inv_mul_cancel₀ h
      generalize (a * d - b * c)⁻¹ = k at hk ⊢
      ext
      · simp; linear_combination p.1 * hk
      · simp; linear_combination p.2 * hk)

lemma planeMap_symm (h : a * d - b * c ≠ 0) (x y : ℝ) :
    ((planeMap a b c d h).symm : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) (x, y) =
      ((a * d - b * c)⁻¹ * (d * x - b * y), (a * d - b * c)⁻¹ * (a * y - c * x)) := rfl

/-- Let two functions determine the points of a set `U`, and let no other point near `p₀` have the same
values. Then the points of `U` are given by a differentiable function of these values near `p₀`. -/
theorem inverse_eventually (hf : HasStrictFDerivAt f
      (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hg : HasStrictFDerivAt g
      (c • ContinuousLinearMap.fst ℝ ℝ ℝ + d • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hdet : a * d - b * c ≠ 0) {N U : Set (ℝ × ℝ)} (hN : N ∈ 𝓝 p₀)
    (hinj : ∀ p ∈ U, ∀ p' ∈ N, f p = f p' → g p = g p' → p = p') :
    ∃ L : ℝ × ℝ → ℝ × ℝ, L (f p₀, g p₀) = p₀ ∧
      HasStrictFDerivAt L ((planeMap a b c d hdet).symm : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) (f p₀, g p₀) ∧
      ∀ᶠ y in 𝓝 (f p₀, g p₀), ∀ p ∈ U, (f p, g p) = y → p = L y := by
  have h : HasStrictFDerivAt (fun p => (f p, g p)) (planeMap a b c d hdet : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) p₀ :=
    hf.prodMk hg
  refine ⟨h.localInverse _ _ _, h.localInverse_apply_image, h.to_localInverse, ?_⟩
  have h1 : ∀ᶠ y in 𝓝 (f p₀, g p₀), h.localInverse _ _ _ y ∈ N :=
    h.localInverse_continuousAt.eventually (by rw [h.localInverse_apply_image]; exact hN)
  filter_upwards [h1, h.eventually_right_inverse] with y hy hy' p hp hpy
  have h2 := hpy.trans hy'.symm
  exact hinj p hp _ hy (congrArg Prod.fst h2) (congrArg Prod.snd h2)

/-- The inverse functions are continuous. -/
theorem inverse_tendsto (hf : HasStrictFDerivAt f
      (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hg : HasStrictFDerivAt g
      (c • ContinuousLinearMap.fst ℝ ℝ ℝ + d • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hdet : a * d - b * c ≠ 0) {N U : Set (ℝ × ℝ)} (hN : N ∈ 𝓝 p₀)
    (hinj : ∀ p ∈ U, ∀ p' ∈ N, f p = f p' → g p = g p' → p = p') {ι : Type*} {l : Filter ι}
    {P : ι → ℝ × ℝ} (hP : ∀ᶠ i in l, P i ∈ U) (h1 : Tendsto (fun i => f (P i)) l (𝓝 (f p₀)))
    (h2 : Tendsto (fun i => g (P i)) l (𝓝 (g p₀))) : Tendsto P l (𝓝 p₀) := by
  obtain ⟨L, L0, hL, hev⟩ := inverse_eventually hf hg hdet hN hinj
  have h3 : Tendsto (fun i => (f (P i), g (P i))) l (𝓝 (f p₀, g p₀)) := h1.prodMk_nhds h2
  have h4 := hL.continuousAt.tendsto.comp h3
  rw [L0] at h4
  refine h4.congr' ?_
  filter_upwards [hP, h3.eventually hev] with i hi hi'
  exact (hi' _ hi rfl).symm

/-- The derivatives of the inverse functions. -/
theorem inverse_hasDerivAt (hf : HasStrictFDerivAt f
      (a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hg : HasStrictFDerivAt g
      (c • ContinuousLinearMap.fst ℝ ℝ ℝ + d • ContinuousLinearMap.snd ℝ ℝ ℝ) p₀)
    (hdet : a * d - b * c ≠ 0) {N U : Set (ℝ × ℝ)} (hN : N ∈ 𝓝 p₀)
    (hinj : ∀ p ∈ U, ∀ p' ∈ N, f p = f p' → g p = g p' → p = p') {P : ℝ → ℝ × ℝ} {u₀ x' y' : ℝ}
    {x y : ℝ → ℝ} (hP : ∀ᶠ u in 𝓝 u₀, P u ∈ U ∧ f (P u) = x u ∧ g (P u) = y u) (h0 : P u₀ = p₀)
    (h1 : HasDerivAt x x' u₀) (h2 : HasDerivAt y y' u₀) :
    HasDerivAt (fun u => (P u).1) ((d * x' - b * y') / (a * d - b * c)) u₀ ∧
      HasDerivAt (fun u => (P u).2) ((a * y' - c * x') / (a * d - b * c)) u₀ := by
  obtain ⟨L, L0, hL, hev⟩ := inverse_eventually hf hg hdet hN hinj
  have e1 : x u₀ = f p₀ := by have := hP.self_of_nhds.2.1; rw [h0] at this; exact this.symm
  have e2 : y u₀ = g p₀ := by have := hP.self_of_nhds.2.2; rw [h0] at this; exact this.symm
  have h3 : HasDerivAt (fun u => (x u, y u)) (x', y') u₀ := by
    simpa using (HasFDerivAt.prodMk h1.hasFDerivAt h2.hasFDerivAt).hasDerivAt
  have hL' : HasFDerivAt L ((planeMap a b c d hdet).symm : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) (x u₀, y u₀) := by
    rw [e1, e2]; exact hL.hasFDerivAt
  have h4 := HasFDerivAt.comp_hasDerivAt u₀ (f := fun u => (x u, y u)) hL' h3
  have hc : Tendsto (fun u => (x u, y u)) (𝓝 u₀) (𝓝 (f p₀, g p₀)) := by
    rw [← e1, ← e2]; exact h3.continuousAt
  have h5 : HasDerivAt P (((planeMap a b c d hdet).symm : (ℝ × ℝ) →L[ℝ] (ℝ × ℝ)) (x', y')) u₀ := by
    refine h4.congr_of_eventuallyEq ?_
    filter_upwards [hP, hc.eventually hev] with u hu hu'
    exact hu' _ hu.1 (by rw [hu.2.1, hu.2.2])
  have k1 := (ContinuousLinearMap.fst ℝ ℝ ℝ).hasFDerivAt.comp_hasDerivAt u₀ h5
  have k2 := (ContinuousLinearMap.snd ℝ ℝ ℝ).hasFDerivAt.comp_hasDerivAt u₀ h5
  rw [planeMap_symm] at k1 k2
  exact ⟨k1.congr_deriv (by simp [div_eq_inv_mul]), k2.congr_deriv (by simp [div_eq_inv_mul])⟩

/-- A function with continuous partial derivatives. -/
lemma strict_of_partials {f f₁ f₂ : ℝ → ℝ → ℝ} {p : ℝ × ℝ}
    (h₁ : ∀ᶠ p in 𝓝 p, HasDerivAt (fun a => f a p.2) (f₁ p.1 p.2) p.1)
    (h₂ : ∀ᶠ p in 𝓝 p, HasDerivAt (fun s => f p.1 s) (f₂ p.1 p.2) p.2)
    (c₁ : ContinuousAt (fun p : ℝ × ℝ => f₁ p.1 p.2) p)
    (c₂ : ContinuousAt (fun p : ℝ × ℝ => f₂ p.1 p.2) p) :
    HasStrictFDerivAt (fun p : ℝ × ℝ => f p.1 p.2) (f₁ p.1 p.2 • ContinuousLinearMap.fst ℝ ℝ ℝ +
      f₂ p.1 p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
  have key := hasStrictFDerivAt_uncurry_coprod (𝕜 := ℝ) (u := p) (f := f)
    (f₁ := fun a s => ContinuousLinearMap.toSpanSingleton ℝ (f₁ a s))
    (f₂ := fun a s => ContinuousLinearMap.toSpanSingleton ℝ (f₂ a s))
    (h₁.mono fun p hp => hp.hasFDerivAt) (h₂.mono fun p hp => hp.hasFDerivAt)
    (((ContinuousLinearMap.toSpanSingletonCLE (𝕜 := ℝ) (E := ℝ)).continuous.continuousAt).comp c₁)
    (((ContinuousLinearMap.toSpanSingletonCLE (𝕜 := ℝ) (E := ℝ)).continuous.continuousAt).comp c₂)
  refine key.congr_fderiv ?_
  ext <;> simp [Function.HasUncurry.uncurry]

end inverse

/-! ### The longitude and the latitude as functions of the azimuth and the arc -/

section fan

variable {e β α τ l : ℝ}

/-- The change of the longitude with the azimuth. -/
noncomputable def tilt (e β α τ : ℝ) : ℝ :=
  shear e β α τ + vel e β α τ * rise' β α τ * sin τ / rad β α τ

lemma continuous_vel_three : Continuous fun q : (ℝ × ℝ) × ℝ => vel e β q.1.1 q.2 := by
  unfold vel rise; fun_prop

lemma continuous_shear (he : e < 1) : Continuous fun p : ℝ × ℝ => shear e β p.1 p.2 := by
  have h1 : Continuous fun q : (ℝ × ℝ) × ℝ => rise β q.1.1 q.2 := by unfold rise; fun_prop
  have h2 : Continuous (Function.uncurry fun (p : ℝ × ℝ) (t : ℝ) =>
      rise β p.1 t * sin t / vel e β p.1 t) :=
    (h1.mul (continuous_sin.comp continuous_snd)).div continuous_vel_three fun _ => (vel_pos he).ne'
  exact continuous_const.mul (continuous_parametric_intervalIntegral_of_continuous h2 continuous_snd)

lemma continuous_rise'' : Continuous fun p : ℝ × ℝ => rise' β p.1 p.2 := by unfold rise'; fun_prop

lemma continuous_field_pair (he : e < 1) : Continuous fun p : ℝ × ℝ => field e β p.1 p.2 := by
  unfold field
  exact (continuous_vel.mul (continuous_sin.comp continuous_snd)).add
    (continuous_rise''.mul (continuous_shear he))

lemma continuous_reach_pair : Continuous fun p : ℝ × ℝ => reach e β p.1 p.2 := by
  have h2 : Continuous (Function.uncurry fun (p : ℝ × ℝ) (t : ℝ) => vel e β p.1 t) :=
    continuous_vel_three
  exact continuous_parametric_intervalIntegral_of_continuous h2 continuous_snd

lemma near_azimuth {p : ℝ × ℝ} (h : p.1 ∈ Ioo 0 π) : ∀ᶠ q in 𝓝 p, q.1 ∈ Ioo 0 π :=
  continuous_fst.continuousAt.eventually (isOpen_Ioo.mem_nhds h)

lemma strict_swing (he : e < 1) (hβ : 0 < cos β) {p : ℝ × ℝ} (h : p.1 ∈ Ioo 0 π) :
    HasStrictFDerivAt (fun p : ℝ × ℝ => swing e β p.1 p.2)
      (tilt e β p.1 p.2 • ContinuousLinearMap.fst ℝ ℝ ℝ +
        pace e β p.1 p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
  have hS := clairaut_pos hβ h
  have hd := rad_pos (τ := p.2) hS
  refine strict_of_partials (f := swing e β) (f₁ := tilt e β) (f₂ := pace e β) ?_ ?_ ?_ ?_
  · filter_upwards [near_azimuth h] with q hq
    exact (hasDerivAt_swing he hβ (hasDerivAt_id' q.1) (hasDerivAt_const q.1 q.2) hq).congr_deriv
      (by unfold tilt; ring)
  · filter_upwards [near_azimuth h] with q hq
    exact hasDerivAt_swing_arc (clairaut_pos hβ hq) q.2
  · exact (continuous_shear he).continuousAt.add ((((continuous_vel.mul continuous_rise'').mul
      (continuous_sin.comp continuous_snd)).continuousAt).div continuous_rad'.continuousAt hd.ne')
  · exact ((continuous_clairaut.mul continuous_vel).continuousAt).div continuous_rad'.continuousAt hd.ne'

lemma strict_rise (p : ℝ × ℝ) : HasStrictFDerivAt (fun p : ℝ × ℝ => rise β p.1 p.2)
    ((-(sin p.2 * clairaut β p.1)) • ContinuousLinearMap.fst ℝ ℝ ℝ +
      rise' β p.1 p.2 • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
  refine strict_of_partials (f := rise β) (f₁ := fun α τ => -(sin τ * clairaut β α)) (f₂ := rise' β)
    (Eventually.of_forall fun q => ?_) (Eventually.of_forall fun q => hasDerivAt_rise_arc q.2) ?_
    continuous_rise''.continuousAt
  · exact (hasDerivAt_rise (β := β) (hasDerivAt_id' q.1) (hasDerivAt_const q.1 q.2)).congr_deriv (by ring)
  · exact ((continuous_sin.comp continuous_snd).mul continuous_clairaut).neg.continuousAt

lemma strict_azimuth (p : ℝ × ℝ) : HasStrictFDerivAt (fun p : ℝ × ℝ => p.1)
    ((1 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ + (0 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) p := by
  have h : ((1 : ℝ) • ContinuousLinearMap.fst ℝ ℝ ℝ + (0 : ℝ) • ContinuousLinearMap.snd ℝ ℝ ℝ) =
      ContinuousLinearMap.fst ℝ ℝ ℝ := by ext <;> simp
  rw [h]
  exact (ContinuousLinearMap.fst ℝ ℝ ℝ).hasStrictFDerivAt

/-- The arc at which the longitude has changed by `l`. -/
noncomputable def arcOn (e β α l : ℝ) : ℝ := Function.invFun (swing e β α) l

lemma swing_arcOn (he : e ≤ 0) (hS : 0 < clairaut β α) (l : ℝ) : swing e β α (arcOn e β α l) = l :=
  Function.invFun_eq (surjective_swing he hS l)

lemma arcOn_swing (he : e ≤ 0) (hS : 0 < clairaut β α) (τ : ℝ) : arcOn e β α (swing e β α τ) = τ :=
  (strictMono_swing (by linarith) hS).injective (swing_arcOn he hS _)

lemma arcOn_zero (he : e ≤ 0) (hS : 0 < clairaut β α) : arcOn e β α 0 = 0 := by
  have := arcOn_swing (e := e) he hS 0; rwa [swing_zero] at this

lemma arcOn_lt (he : e ≤ 0) (hS : 0 < clairaut β α) : arcOn e β α l < τ ↔ l < swing e β α τ := by
  rw [← (strictMono_swing (e := e) (by linarith) hS).lt_iff_lt, swing_arcOn he hS]

lemma lt_arcOn (he : e ≤ 0) (hS : 0 < clairaut β α) : τ < arcOn e β α l ↔ swing e β α τ < l := by
  rw [← (strictMono_swing (e := e) (by linarith) hS).lt_iff_lt, swing_arcOn he hS]

lemma arcOn_pos (he : e ≤ 0) (hS : 0 < clairaut β α) (h : 0 < l) : 0 < arcOn e β α l := by
  rw [lt_arcOn he hS, swing_zero]; exact h

/-- The derivative of `arcOn`. -/
lemma hasDerivAt_arcOn (he : e ≤ 0) (hβ : 0 < cos β) {a m : ℝ → ℝ} {a' m' x : ℝ}
    (ha : HasDerivAt a a' x) (hm : HasDerivAt m m' x) (h0 : a x ∈ Ioo 0 π) :
    HasDerivAt (fun x => arcOn e β (a x) (m x)) ((m' - tilt e β (a x) (arcOn e β (a x) (m x)) * a') /
      pace e β (a x) (arcOn e β (a x) (m x))) x := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ h0
  have hp := pace_pos (e := e) (τ := arcOn e β (a x) (m x)) he1 hS
  have key := inverse_hasDerivAt (p₀ := (a x, arcOn e β (a x) (m x)))
    (strict_azimuth _) (strict_swing he1 hβ (p := (a x, arcOn e β (a x) (m x))) h0)
    (by simpa using hp.ne') (N := {p | p.1 ∈ Ioo 0 π}) (U := {p | p.1 ∈ Ioo 0 π}) (near_azimuth h0)
    (fun p hp p' hp' h1 h2 => by
      have hS' := clairaut_pos hβ hp
      refine Prod.ext h1 ((strictMono_swing (e := e) he1 hS').injective ?_)
      have h3 : p.1 = p'.1 := h1
      rw [h3] at h2 ⊢; exact h2)
    (P := fun u => (a u, arcOn e β (a u) (m u))) (x := a) (y := m) ?_ rfl ha hm
  · exact key.2.congr_deriv (by simp)
  · filter_upwards [ha.continuousAt.eventually (isOpen_Ioo.mem_nhds h0)] with u hu
    exact ⟨hu, rfl, swing_arcOn he (clairaut_pos hβ hu) _⟩

/-- The latitude at a fixed longitude falls with the azimuth. -/
lemma hasDerivAt_height (he : e ≤ 0) (hβ : 0 < cos β) (h0 : α ∈ Ioo 0 π) (l : ℝ) :
    HasDerivAt (fun α => rise β α (arcOn e β α l)) (-(rad β α (arcOn e β α l) *
      field e β α (arcOn e β α l) / (clairaut β α * vel e β α (arcOn e β α l)))) α := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ h0
  have hv := vel_pos (β := β) (α := α) (τ := arcOn e β α l) he1
  have hd := rad_pos (τ := arcOn e β α l) hS
  have hr := rad_eq (β := β) (α := α) (τ := arcOn e β α l)
  refine (hasDerivAt_rise (β := β) (hasDerivAt_id' α) (hasDerivAt_arcOn he hβ (hasDerivAt_id' α)
    (hasDerivAt_const α l) h0)).congr_deriv ?_
  unfold tilt pace field
  generalize arcOn e β α l = t at *
  field_simp
  linear_combination (sin t * vel e β α t) * hr

/-- The length up to a fixed longitude. -/
lemma hasDerivAt_reach_on (he : e ≤ 0) (hβ : 0 < cos β) (h0 : α ∈ Ioo 0 π) (l : ℝ) :
    HasDerivAt (fun α => reach e β α (arcOn e β α l))
      (fall β α (arcOn e β α l) * field e β α (arcOn e β α l)) α := by
  have he1 : e < 1 := by linarith
  have hS := clairaut_pos hβ h0
  have hv := vel_pos (β := β) (α := α) (τ := arcOn e β α l) he1
  have hd := rad_pos (τ := arcOn e β α l) hS
  have hr := rad_eq (β := β) (α := α) (τ := arcOn e β α l)
  refine (hasDerivAt_reach (β := β) he1 (hasDerivAt_id' α) (hasDerivAt_arcOn he hβ (hasDerivAt_id' α)
    (hasDerivAt_const α l) h0)).congr_deriv ?_
  unfold tilt pace field fall
  generalize arcOn e β α l = t at *
  field_simp
  linear_combination (-(shear e β α t)) * hr

/-- **At a fixed longitude the latitude determines the azimuth.** -/
theorem height_strictAnti (he : e < 0) (hβ : 0 < cos β) (h0 : 0 < l) (h1 : l ≤ π) :
    StrictAntiOn (fun α => rise β α (arcOn e β α l)) (Ioo 0 π) := by
  refine strictAntiOn_of_deriv_neg (convex_Ioo _ _)
    (fun α hα => (hasDerivAt_height he.le hβ hα l).continuousAt.continuousWithinAt) fun α hα => ?_
  rw [interior_Ioo] at hα
  rw [(hasDerivAt_height he.le hβ hα l).deriv, neg_lt_zero]
  have hS := clairaut_pos hβ hα
  exact div_pos (mul_pos (rad_pos hS) (field_pos_of_swing he hS (arcOn_pos he.le hS h0)
    (by rw [swing_arcOn he.le hS]; exact h1))) (mul_pos hS (vel_pos (by linarith)))

/-- Two rays with the same change of the longitude, at most `π`, do not meet. -/
lemma azimuth_unique (he : e < 0) (hβ : 0 < cos β) {α α' τ τ' : ℝ} (hα : α ∈ Ioo 0 π)
    (hα' : α' ∈ Ioo 0 π) (h0 : 0 < swing e β α τ) (h1 : swing e β α τ ≤ π)
    (hs : swing e β α τ = swing e β α' τ') (hr : rise β α τ = rise β α' τ') : α = α' ∧ τ = τ' := by
  have hS := clairaut_pos hβ hα
  have hS' := clairaut_pos hβ hα'
  have e1 : arcOn e β α (swing e β α τ) = τ := arcOn_swing he.le hS τ
  have e2 : arcOn e β α' (swing e β α τ) = τ' := by rw [hs]; exact arcOn_swing he.le hS' τ'
  have h2 : α = α' := (height_strictAnti he hβ h0 h1).injOn hα hα' (by simp only [e1, e2, hr])
  refine ⟨h2, ?_⟩
  rw [← e1, ← e2, h2]

end fan

end Crossings
