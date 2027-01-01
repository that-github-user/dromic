import Crossings.Shortest
import Crossings.ArcLength
import Mathlib.Analysis.Calculus.FDeriv.WithLp

/-!
# The curves are geodesics, and their length is the length in space

A curve on a surface is a geodesic if its unit tangent turns only in the direction of the normal of
the surface. This file verifies this property for the curves `Geodesic.point`. Their speed with
respect to the arc is `w`, so `Geodesic.length` is the length in space. It agrees with the total
variation, the supremum of the lengths of all inscribed polygons.
-/

open Real Set Filter Topology

namespace Crossings

/-- A curve in space may be differentiated coordinate by coordinate. -/
lemma hasStrictDerivAt_space {c : ℝ → Space} {c' : Space} {t : ℝ}
    (h : ∀ i, HasStrictDerivAt (fun x => c x i) (c' i) t) : HasStrictDerivAt c c' t := by
  rw [hasStrictDerivAt_iff_hasStrictFDerivAt, hasStrictFDerivAt_piLp]
  intro i
  exact (h i).hasStrictFDerivAt

namespace Geodesic

variable (g : Geodesic) (f : ℝ)

/-- The speed `w` of the geodesic with respect to the arc. -/
noncomputable def speed (σ : ℝ) : ℝ := ww (ecc f) g.C σ

/-- The component of the velocity in the direction of `-(cos σ)' = sin σ`, before the rotation. -/
noncomputable def along (σ : ℝ) : ℝ := -(sin σ * (1 - ecc f * g.S ^ 2 / (1 + g.speed f σ)))

/-- The other component of the velocity in the plane of the equator, before the rotation. -/
noncomputable def across (σ : ℝ) : ℝ := cos σ * (g.S - ecc f * g.S / (1 + g.speed f σ))

/-- The derivative of the point with respect to the arc. -/
noncomputable def velocity (σ : ℝ) : Space :=
  !₂[g.along f σ * cos (g.angle f σ) - g.across f σ * sin (g.angle f σ),
     g.along f σ * sin (g.angle f σ) + g.across f σ * cos (g.angle f σ),
     (1 - f) * (g.C * cos σ)]

/-- The normal of the ellipsoid `x² + y² + z² / (1 - f)² = 1` in a point of the geodesic: half the
gradient of the left side. -/
noncomputable def normal (σ : ℝ) : Space :=
  !₂[g.point f σ 0, g.point f σ 1, g.point f σ 2 / (1 - f) ^ 2]

/-- The unit tangent. -/
noncomputable def tangent (σ : ℝ) : Space := (g.speed f σ)⁻¹ • g.velocity f σ

/-- The factor between the derivative of the unit tangent and the normal. -/
noncomputable def bend (σ : ℝ) : ℝ := (1 - ecc f) * (1 - ecc f * g.S ^ 2) / g.speed f σ ^ 3

variable {f}

lemma speed_pos (hf : f < 1) (σ : ℝ) : 0 < g.speed f σ := ww_pos g.circle (ecc_lt_one hf)

lemma speed_sq (hf : f < 1) (σ : ℝ) :
    g.speed f σ ^ 2 = 1 - ecc f * (cos σ ^ 2 + (g.S * sin σ) ^ 2) := by
  rw [← dd_eq' g.circle]; exact ww_sq g.circle (ecc_lt_one hf)

lemma hasStrictDerivAt_angle (σ : ℝ) :
    HasStrictDerivAt (g.angle f) (-(ecc f * g.S / (1 + g.speed f σ))) σ := by
  have h := ((hasStrictDerivAt_integral (continuous_lag_rate (e := ecc f) (C := g.C)) σ).const_mul
    (ecc f * g.S)).const_sub g.node
  refine h.congr_deriv ?_
  unfold speed; ring

lemma hasDerivAt_speed (hf : f < 1) (σ : ℝ) :
    HasDerivAt (g.speed f) (ecc f * g.C ^ 2 * sin σ * cos σ / g.speed f σ) σ := by
  have h := (((hasDerivAt_dd (C := g.C) σ).const_mul (ecc f)).const_sub 1).sqrt
    (root_pos g.circle (ecc_lt_one hf)).ne'
  refine h.congr_deriv ?_
  have := g.speed_pos hf σ
  change -(ecc f * -(2 * g.C ^ 2 * sin σ * cos σ)) / (2 * g.speed f σ) = _
  field_simp

/-- The derivative of the point is the velocity. -/
theorem hasStrictDerivAt_point (σ : ℝ) : HasStrictDerivAt (g.point f) (g.velocity f σ) σ := by
  have ha := g.hasStrictDerivAt_angle (f := f) σ
  have hs := hasStrictDerivAt_sin σ
  have hc := hasStrictDerivAt_cos σ
  refine hasStrictDerivAt_space fun i => ?_
  fin_cases i
  · refine ((hc.fun_mul ha.cos).fun_sub ((hs.const_mul g.S).fun_mul ha.sin)).congr_deriv ?_
    simp only [velocity, along, across]
    simp
    ring
  · refine ((hc.fun_mul ha.sin).fun_add ((hs.const_mul g.S).fun_mul ha.cos)).congr_deriv ?_
    simp only [velocity, along, across]
    simp
    ring
  · exact (hs.const_mul g.C).const_mul (1 - f)

/-- The speed in space is `w`. -/
theorem norm_velocity (hf : f < 1) (σ : ℝ) : ‖g.velocity f σ‖ = g.speed f σ := by
  have hw := g.speed_pos hf σ
  have hq := g.speed_sq hf σ
  have h1 : 1 + g.speed f σ ≠ 0 := by positivity
  have h2 := sin_sq_add_cos_sq (g.angle f σ)
  have h3 := sin_sq_add_cos_sq σ
  have h4 := g.circle
  have he : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  have key : g.along f σ ^ 2 + g.across f σ ^ 2 + (1 - f) ^ 2 * (g.C * cos σ) ^ 2 =
      g.speed f σ ^ 2 := by
    unfold along across
    rw [he, show (g.C * cos σ) ^ 2 = (1 - g.S ^ 2) * cos σ ^ 2 by rw [← h4]; ring]
    generalize g.speed f σ = w at *
    generalize ecc f = e at *
    generalize g.S = S at *
    field_simp
    linear_combination (S ^ 2 * cos σ ^ 2 * e + S ^ 2 * e * sin σ ^ 2 + cos σ ^ 2 + sin σ ^ 2 -
      w ^ 2 - 2 * w - 2) * hq + (-S ^ 4 * e ^ 2 * sin σ ^ 2 - S ^ 2 * cos σ ^ 2 * e ^ 2 -
      S ^ 2 * e * sin σ ^ 2 - cos σ ^ 2 * e + 2 * w + 2) * h3
  rw [EuclideanSpace.norm_eq, Fin.sum_univ_three, sqrt_eq_iff_mul_self_eq (by positivity) hw.le]
  simp only [velocity, Real.norm_eq_abs, sq_abs]
  simp
  linear_combination key + (g.along f σ ^ 2 + g.across f σ ^ 2) * h2

/-- **Length.** The length of a segment is its total variation. -/
theorem eVariationOn_point (hf : f < 1) {u v : ℝ} (h : u ≤ v) :
    eVariationOn (g.point f) (Icc u v) = ENNReal.ofReal (g.length f v - g.length f u) :=
  eVariationOn_eq_length (fun t => (g.hasStrictDerivAt_point t).hasDerivAt)
    (fun t => by rw [g.norm_velocity hf]; exact hasDerivAt_len t) h

/-! ### The unit tangent -/

lemma hasDerivAt_along (hf : f < 1) (σ : ℝ) :
    HasDerivAt (fun t => g.along f t / g.speed f t)
      (-(ecc f * g.S / (1 + g.speed f σ)) * (g.across f σ / g.speed f σ) - g.bend f σ * cos σ) σ := by
  have hw := g.speed_pos hf σ
  have hq := g.speed_sq hf σ
  have h1 : 1 + g.speed f σ ≠ 0 := by positivity
  have h3 := sin_sq_add_cos_sq σ
  have h4 := g.circle
  have hd := g.hasDerivAt_speed hf σ
  have h := (((hasDerivAt_sin σ).fun_mul (((hasDerivAt_const σ (ecc f * g.S ^ 2)).fun_div
    (hd.const_add 1) h1).const_sub 1)).fun_neg).fun_div hd hw.ne'
  refine h.congr_deriv ?_
  unfold across bend
  rw [show g.C ^ 2 = 1 - g.S ^ 2 by linarith]
  generalize g.speed f σ = w at *
  generalize ecc f = e at *
  generalize g.S = S at *
  have hw' := hw.ne'
  field_simp
  linear_combination (cos σ * (2 * S ^ 2 * e * w + S ^ 2 * e + cos σ ^ 2 * e + e * sin σ ^ 2 - e -
    w ^ 2 - 2 * w - 1)) * hq - (cos σ * e * (S ^ 2 * e * sin σ ^ 2 + 2 * S ^ 2 * e * w + S ^ 2 * e +
    cos σ ^ 2 * e - 2 * w - 2)) * h3

lemma hasDerivAt_across (hf : f < 1) (σ : ℝ) :
    HasDerivAt (fun t => g.across f t / g.speed f t)
      (ecc f * g.S / (1 + g.speed f σ) * (g.along f σ / g.speed f σ) -
        g.bend f σ * (g.S * sin σ)) σ := by
  have hw := g.speed_pos hf σ
  have hq := g.speed_sq hf σ
  have h1 : 1 + g.speed f σ ≠ 0 := by positivity
  have h3 := sin_sq_add_cos_sq σ
  have h4 := g.circle
  have hd := g.hasDerivAt_speed hf σ
  have h := ((hasDerivAt_cos σ).fun_mul (((hasDerivAt_const σ (ecc f * g.S)).fun_div
    (hd.const_add 1) h1).const_sub g.S)).fun_div hd hw.ne'
  refine h.congr_deriv ?_
  unfold along bend
  rw [show g.C ^ 2 = 1 - g.S ^ 2 by linarith]
  generalize g.speed f σ = w at *
  generalize ecc f = e at *
  generalize g.S = S at *
  have hw' := hw.ne'
  field_simp
  linear_combination (S * sin σ * (S ^ 2 * cos σ ^ 2 * e + S ^ 2 * e * sin σ ^ 2 - S ^ 2 * e +
    2 * e * w + e - w ^ 2 - 2 * w - 1)) * hq - (S ^ 3 * e * sin σ * (S ^ 2 * e * sin σ ^ 2 +
    cos σ ^ 2 * e + 2 * e * w + e - 2 * w - 2)) * h3

lemma hasDerivAt_up (hf : f < 1) (σ : ℝ) :
    HasDerivAt (fun t => (1 - f) * (g.C * cos t) / g.speed f t)
      (-(g.bend f σ * ((1 - f) * (g.C * sin σ) / (1 - f) ^ 2))) σ := by
  have hw := g.speed_pos hf σ
  have hq := g.speed_sq hf σ
  have h3 := sin_sq_add_cos_sq σ
  have h4 := g.circle
  have h5 : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have he : 1 - ecc f = (1 - f) ^ 2 := by unfold ecc; ring
  have h := (((hasDerivAt_cos σ).const_mul g.C).const_mul (1 - f)).fun_div
    (g.hasDerivAt_speed hf σ) hw.ne'
  refine h.congr_deriv ?_
  unfold bend
  rw [he]
  generalize g.speed f σ = w at *
  generalize ecc f = e at *
  have hw' := hw.ne'
  field_simp
  linear_combination (-g.C * sin σ) * hq + (g.C * g.S ^ 2 * e * sin σ) * h3 -
    (g.C * cos σ ^ 2 * e * sin σ) * h4

/-- **The curves are geodesics.** The unit tangent turns only in the direction of the normal of the
ellipsoid. -/
theorem hasDerivAt_tangent (hf : f < 1) (σ : ℝ) :
    HasDerivAt (g.tangent f) (-(g.bend f σ) • g.normal f σ) σ := by
  have hA := g.hasDerivAt_along hf σ
  have hB := g.hasDerivAt_across hf σ
  have hZ := g.hasDerivAt_up hf σ
  have ha := (g.hasStrictDerivAt_angle (f := f) σ).hasDerivAt
  rw [hasDerivAt_iff_hasFDerivAt, ← hasFDerivWithinAt_univ, hasFDerivWithinAt_piLp]
  intro i
  rw [hasFDerivWithinAt_univ]
  refine HasDerivAt.hasFDerivAt (f' := (-(g.bend f σ) • g.normal f σ) i) ?_
  fin_cases i
  · refine ((hA.fun_mul ha.cos).fun_sub (hB.fun_mul ha.sin)).congr_deriv ?_ |>.congr_of_eventuallyEq ?_
    · simp [normal]; ring
    · refine Eventually.of_forall fun t => ?_
      simp [tangent, velocity]; ring
  · refine ((hA.fun_mul ha.sin).fun_add (hB.fun_mul ha.cos)).congr_deriv ?_ |>.congr_of_eventuallyEq ?_
    · simp [normal]; ring
    · refine Eventually.of_forall fun t => ?_
      simp [tangent, velocity]; ring
  · refine hZ.congr_deriv ?_ |>.congr_of_eventuallyEq ?_
    · simp [normal]
    · refine Eventually.of_forall fun t => ?_
      simp [tangent, velocity]; ring

end Geodesic

end Crossings
