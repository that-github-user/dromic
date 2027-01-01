import Crossings.Curve
import Crossings.Parameter

/-!
# All geodesics that start in one point

A geodesic starts in the point with the reduced latitude `β` and the longitude `l`, with the azimuth
`α`. This file describes it as a function of `α` and of the arc `τ` on the auxiliary sphere, and it
computes how the geodesic moves if `α` changes. The result is a number `field`, the distance between
neighboring geodesics (a Jacobi field). On a prolate ellipsoid it is not larger than on a sphere with
the radius `b`, as long as the length is at most `π b / 2`.
-/

open Real Set Filter Topology intervalIntegral

namespace Crossings

/-! ### The great circle -/

/-- The sine of the reduced latitude at the arc `τ`. -/
noncomputable def rise (β α τ : ℝ) : ℝ := cos τ * sin β + sin τ * (cos α * cos β)

/-- The derivative of `rise`. -/
noncomputable def rise' (β α τ : ℝ) : ℝ := -(sin τ * sin β) + cos τ * (cos α * cos β)

/-- Clairaut's constant. -/
noncomputable def clairaut (β α : ℝ) : ℝ := cos β * sin α

/-- The speed with respect to the arc. -/
noncomputable def vel (e β α τ : ℝ) : ℝ := √(1 - e * (1 - rise β α τ ^ 2))

/-- The length of the geodesic. -/
noncomputable def reach (e β α τ : ℝ) : ℝ := ∫ t in (0 : ℝ)..τ, vel e β α t

/-- The angle by which the great circle is turned at the arc `τ`. -/
noncomputable def twist (e β α τ : ℝ) : ℝ :=
  -e * clairaut β α * ∫ t in (0 : ℝ)..τ, 1 / (1 + vel e β α t)

/-- The integral that describes the change of the length with the azimuth. -/
noncomputable def shear (e β α τ : ℝ) : ℝ :=
  -e * ∫ t in (0 : ℝ)..τ, rise β α t * sin t / vel e β α t

/-- The distance between neighboring geodesics, divided by the change of the azimuth. -/
noncomputable def field (e β α τ : ℝ) : ℝ :=
  vel e β α τ * sin τ + rise' β α τ * shear e β α τ

/-- The derivative of `field` with respect to the length. -/
noncomputable def field' (e β α τ : ℝ) : ℝ :=
  cos τ - rise β α τ * shear e β α τ / vel e β α τ

section basic

variable {e β α τ : ℝ}

lemma rise_sq : rise β α τ ^ 2 + rise' β α τ ^ 2 + clairaut β α ^ 2 = 1 := by
  unfold rise rise' clairaut
  linear_combination (cos α ^ 2 * cos β ^ 2 + sin β ^ 2) * sin_sq_add_cos_sq τ +
    cos β ^ 2 * sin_sq_add_cos_sq α + sin_sq_add_cos_sq β

lemma rise_sq_le : rise β α τ ^ 2 ≤ 1 := by
  nlinarith [rise_sq (β := β) (α := α) (τ := τ), sq_nonneg (rise' β α τ), sq_nonneg (clairaut β α)]

lemma vel_root_pos (he : e < 1) : 0 < 1 - e * (1 - rise β α τ ^ 2) := by
  have h1 := rise_sq_le (β := β) (α := α) (τ := τ)
  have h2 := sq_nonneg (rise β α τ)
  rcases le_total 0 e with h | h <;> nlinarith

lemma vel_pos (he : e < 1) : 0 < vel e β α τ := sqrt_pos.2 (vel_root_pos he)

lemma vel_sq (he : e < 1) : vel e β α τ ^ 2 = 1 - e * (1 - rise β α τ ^ 2) :=
  sq_sqrt (vel_root_pos he).le

lemma hasDerivAt_rise {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) : HasDerivAt (fun x => rise β (a x) (s x))
      (rise' β (a x) (s x) * s' - sin (s x) * clairaut β (a x) * a') x := by
  refine ((hs.cos.mul_const (sin β)).fun_add
    (hs.sin.fun_mul (ha.cos.mul_const (cos β)))).congr_deriv ?_
  unfold rise' clairaut; ring

lemma hasDerivAt_rise' {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) : HasDerivAt (fun x => rise' β (a x) (s x))
      (-(rise β (a x) (s x) * s') - cos (s x) * clairaut β (a x) * a') x := by
  refine (((hs.sin.mul_const (sin β)).fun_neg).fun_add
    (hs.cos.fun_mul (ha.cos.mul_const (cos β)))).congr_deriv ?_
  unfold rise clairaut; ring

lemma hasDerivAt_vel (he : e < 1) {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) : HasDerivAt (fun x => vel e β (a x) (s x))
      (e * rise β (a x) (s x) * (rise' β (a x) (s x) * s' - sin (s x) * clairaut β (a x) * a') /
        vel e β (a x) (s x)) x := by
  have h := ((((hasDerivAt_rise (β := β) ha hs).fun_pow 2).const_sub 1).const_mul e).const_sub 1
  refine (h.sqrt (vel_root_pos he).ne').congr_deriv ?_
  have := vel_pos (β := β) (α := a x) (τ := s x) he
  change _ / (2 * vel e β (a x) (s x)) = _
  field_simp
  push_cast; ring

lemma continuous_rise : Continuous fun p : ℝ × ℝ => rise β p.1 p.2 := by unfold rise; fun_prop

lemma continuous_clairaut : Continuous fun p : ℝ × ℝ => clairaut β p.1 := by
  unfold clairaut; fun_prop

lemma continuous_vel : Continuous fun p : ℝ × ℝ => vel e β p.1 p.2 := by
  unfold vel
  exact (continuous_const.sub (continuous_const.mul
    (continuous_const.sub (continuous_rise.pow 2)))).sqrt

lemma continuous_vel' (α : ℝ) : Continuous (vel e β α) := by
  unfold vel rise; fun_prop

lemma continuous_rise_right (α : ℝ) : Continuous (rise β α) := by
  unfold rise; fun_prop

lemma continuous_shear_rate (he : e < 1) (α : ℝ) :
    Continuous fun t => rise β α t * sin t / vel e β α t :=
  ((continuous_rise_right α).mul continuous_sin).div (continuous_vel' α) fun _ => (vel_pos he).ne'

lemma continuous_twist_rate (α : ℝ) : Continuous fun t => 1 / (1 + vel e β α t) :=
  continuous_const.div (continuous_const.add (continuous_vel' α)) fun t => by
    have : 0 ≤ vel e β α t := sqrt_nonneg _
    positivity

lemma hasDerivAt_shear (he : e < 1) (τ : ℝ) :
    HasDerivAt (shear e β α) (-e * (rise β α τ * sin τ / vel e β α τ)) τ :=
  ((hasStrictDerivAt_integral (continuous_shear_rate he α) τ).hasDerivAt).const_mul (-e)

end basic

/-! ### The change with the azimuth -/

section azimuth

variable {e β : ℝ}

/-- The length changes with the azimuth like `S` times `shear`. -/
theorem hasDerivAt_reach (he : e < 1) {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) : HasDerivAt (fun x => reach e β (a x) (s x))
      (vel e β (a x) (s x) * s' + clairaut β (a x) * shear e β (a x) (s x) * a') x := by
  have h := hasDerivAt_integral_moving (φ := fun a t => vel e β a t)
    (φ' := fun a t => -(e * clairaut β a) * (rise β a t * sin t / vel e β a t)) continuous_vel
    (((continuous_const.mul continuous_clairaut).neg).mul ((continuous_rise.mul
      (continuous_sin.comp continuous_snd)).div continuous_vel fun _ => (vel_pos he).ne'))
    (fun a t => (hasDerivAt_vel he (hasDerivAt_id' a) (hasDerivAt_const a t)).congr_deriv (by ring))
    ha hs
  refine h.congr_deriv ?_
  rw [intervalIntegral.integral_const_mul]
  unfold shear; ring

/-- The change of `twist` with the azimuth. -/
theorem hasDerivAt_twist (he : e < 1) {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) : HasDerivAt (fun x => twist e β (a x) (s x))
      ((shear e β (a x) (s x) - e * rise' β (a x) (s x) * sin (s x) / (1 + vel e β (a x) (s x))) * a' -
        e * clairaut β (a x) / (1 + vel e β (a x) (s x)) * s') x := by
  have h1 : ∀ a t, 1 + vel e β a t ≠ 0 := fun a t => by
    have := vel_pos (β := β) (α := a) (τ := t) he; positivity
  have h := hasDerivAt_integral_moving (φ := fun a t => 1 / (1 + vel e β a t))
    (φ' := fun a t => e * clairaut β a * (rise β a t * sin t /
      (vel e β a t * (1 + vel e β a t) ^ 2)))
    (continuous_const.div (continuous_const.add continuous_vel) fun _ => h1 _ _)
    ((continuous_const.mul continuous_clairaut).mul ((continuous_rise.mul
      (continuous_sin.comp continuous_snd)).div (continuous_vel.mul
        ((continuous_const.add continuous_vel).pow 2)) fun _ =>
          mul_ne_zero (vel_pos he).ne' (pow_ne_zero 2 (h1 _ _))))
    (fun a t => by
      have := vel_pos (β := β) (α := a) (τ := t) he
      have h2 := h1 a t
      refine ((hasDerivAt_const a (1 : ℝ)).fun_div ((hasDerivAt_vel he (hasDerivAt_id' a)
        (hasDerivAt_const a t)).const_add 1) (h1 a t)).congr_deriv ?_
      field_simp
      ring)
    ha hs
  have hc : HasDerivAt (fun x => -e * clairaut β (a x)) (-e * (cos β * (cos (a x) * a'))) x := by
    unfold clairaut
    exact ((ha.sin.const_mul (cos β)).const_mul (-e)).congr_deriv (by ring)
  refine (hc.fun_mul h).congr_deriv ?_
  -- An identity between integrals
  have key : ∀ α τ : ℝ, -e * (cos β * cos α) * (∫ t in (0 : ℝ)..τ, 1 / (1 + vel e β α t)) +
      -e * clairaut β α * (∫ t in (0 : ℝ)..τ, e * clairaut β α * (rise β α t * sin t /
        (vel e β α t * (1 + vel e β α t) ^ 2))) =
      shear e β α τ - e * rise' β α τ * sin τ / (1 + vel e β α τ) := by
    intro α τ
    have cont : Continuous fun t => e * clairaut β α * (rise β α t * sin t /
        (vel e β α t * (1 + vel e β α t) ^ 2)) :=
      continuous_const.mul (((continuous_rise_right α).mul continuous_sin).div
        ((continuous_vel' α).mul ((continuous_const.add (continuous_vel' α)).pow 2)) fun _ =>
          mul_ne_zero (vel_pos he).ne' (pow_ne_zero 2 (h1 _ _)))
    have d : ∀ τ, HasDerivAt (fun τ => -e * (cos β * cos α) *
        (∫ t in (0 : ℝ)..τ, 1 / (1 + vel e β α t)) +
      -e * clairaut β α * (∫ t in (0 : ℝ)..τ, e * clairaut β α * (rise β α t * sin t /
        (vel e β α t * (1 + vel e β α t) ^ 2))) -
      (shear e β α τ - e * rise' β α τ * sin τ / (1 + vel e β α τ))) 0 τ := by
      intro τ
      have hv := vel_pos (β := β) (α := α) (τ := τ) he
      have hq := vel_sq (β := β) (α := α) (τ := τ) he
      have h2 := h1 α τ
      have a1 := ((hasStrictDerivAt_integral (continuous_twist_rate (e := e) (β := β) α)
        τ).hasDerivAt).const_mul (-e * (cos β * cos α))
      have a2 := ((hasStrictDerivAt_integral cont τ).hasDerivAt).const_mul (-e * clairaut β α)
      have a3 := hasDerivAt_shear (β := β) (α := α) he τ
      have a4 := (((hasDerivAt_rise' (β := β) (hasDerivAt_const τ α)
        (hasDerivAt_id' τ)).const_mul e).fun_mul (hasDerivAt_sin τ)).fun_div
          ((hasDerivAt_vel he (hasDerivAt_const τ α) (hasDerivAt_id' τ)).const_add 1) h2
      refine ((a1.fun_add a2).fun_sub (a3.fun_sub a4)).congr_deriv ?_
      have hr := rise_sq (β := β) (α := α) (τ := τ)
      have hd : cos β * cos α = rise β α τ * sin τ + rise' β α τ * cos τ := by
        unfold rise rise'
        linear_combination (-(cos α * cos β)) * sin_sq_add_cos_sq τ
      rw [hd]
      generalize vel e β α τ = w at *
      generalize rise β α τ = z at *
      generalize rise' β α τ = q at *
      generalize clairaut β α = S at *
      field_simp
      linear_combination (-(e * z * sin τ)) * hq - (e ^ 2 * z * sin τ) * hr
    have := is_const_of_deriv_eq_zero (fun τ => (d τ).differentiableAt) (fun τ => (d τ).deriv) τ 0
    simp only [integral_same, mul_zero, sin_zero, zero_div, sub_zero, shear, add_zero] at this
    unfold shear
    linarith
  have := key (a x) (s x)
  linear_combination a' * this

end azimuth

/-! ### The geodesic in space -/

/-- The first coordinate on the auxiliary sphere, if the start has the longitude `0`. -/
noncomputable def fore (β α τ : ℝ) : ℝ := cos τ * cos β - sin τ * (cos α * sin β)

/-- The second coordinate on the auxiliary sphere, if the start has the longitude `0`. -/
noncomputable def side (α τ : ℝ) : ℝ := sin τ * sin α

/-- The point at the arc `τ` of the geodesic that starts at the reduced latitude `β` and the
longitude `l` with the azimuth `α`. -/
noncomputable def ray (f β l α τ : ℝ) : Space :=
  !₂[fore β α τ * cos (l + twist (ecc f) β α τ) - side α τ * sin (l + twist (ecc f) β α τ),
     fore β α τ * sin (l + twist (ecc f) β α τ) + side α τ * cos (l + twist (ecc f) β α τ),
     (1 - f) * rise β α τ]

section space

variable {f β l : ℝ}

@[simp] lemma ray_zero (α τ : ℝ) : ray f β l α τ 0 =
    fore β α τ * cos (l + twist (ecc f) β α τ) - side α τ * sin (l + twist (ecc f) β α τ) := rfl

@[simp] lemma ray_one (α τ : ℝ) : ray f β l α τ 1 =
    fore β α τ * sin (l + twist (ecc f) β α τ) + side α τ * cos (l + twist (ecc f) β α τ) := rfl

@[simp] lemma ray_two (α τ : ℝ) : ray f β l α τ 2 = (1 - f) * rise β α τ := rfl

lemma fore_sq (β α τ : ℝ) : fore β α τ ^ 2 + side α τ ^ 2 + rise β α τ ^ 2 = 1 := by
  unfold fore side rise
  linear_combination (cos α ^ 2 * sin β ^ 2 + cos α ^ 2 * cos β ^ 2 + sin α ^ 2) *
    sin_sq_add_cos_sq τ + (1 - cos τ ^ 2) * sin_sq_add_cos_sq α +
      (cos α ^ 2 + cos τ ^ 2 - cos α ^ 2 * cos τ ^ 2) * sin_sq_add_cos_sq β

/-- The rays lie on the ellipsoid. -/
lemma ray_mem (hf : f < 1) (α τ : ℝ) : ray f β l α τ ∈ ellipsoid f := by
  have h1 : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  simp only [ellipsoid, mem_ofPred_eq, ray_zero, ray_one, ray_two]
  rw [mul_div_cancel_left₀ _ h1]
  linear_combination (fore β α τ ^ 2 + side α τ ^ 2) *
    sin_sq_add_cos_sq (l + twist (ecc f) β α τ) + fore_sq β α τ

/-- A curve in space may be differentiated coordinate by coordinate. -/
lemma hasDerivAt_space {c : ℝ → Space} {c' : Space} {t : ℝ}
    (h : ∀ i, HasDerivAt (fun x => c x i) (c' i) t) : HasDerivAt c c' t := by
  rw [hasDerivAt_iff_hasFDerivAt, ← hasFDerivWithinAt_univ, hasFDerivWithinAt_piLp]
  intro i
  rw [hasFDerivWithinAt_univ]
  exact (h i).hasFDerivAt

/-- The rate of `twist` if the azimuth and the arc have the rates `a'` and `s'`. -/
noncomputable def twistRate (e β α τ a' s' : ℝ) : ℝ :=
  (shear e β α τ - e * rise' β α τ * sin τ / (1 + vel e β α τ)) * a' -
    e * clairaut β α / (1 + vel e β α τ) * s'

/-- The first component of the velocity in the turning frame. -/
noncomputable def foreRate (e β α τ a' s' : ℝ) : ℝ :=
  (-(sin τ * cos β) - cos τ * (cos α * sin β)) * s' + sin τ * (sin α * sin β) * a' -
    twistRate e β α τ a' s' * side α τ

/-- The second component of the velocity in the turning frame. -/
noncomputable def sideRate (e β α τ a' s' : ℝ) : ℝ :=
  cos τ * sin α * s' + sin τ * cos α * a' + twistRate e β α τ a' s' * fore β α τ

/-- The velocity of a point that moves over the rays. -/
noncomputable def rayRate (f β l α τ a' s' : ℝ) : Space :=
  !₂[foreRate (ecc f) β α τ a' s' * cos (l + twist (ecc f) β α τ) -
       sideRate (ecc f) β α τ a' s' * sin (l + twist (ecc f) β α τ),
     foreRate (ecc f) β α τ a' s' * sin (l + twist (ecc f) β α τ) +
       sideRate (ecc f) β α τ a' s' * cos (l + twist (ecc f) β α τ),
     (1 - f) * (rise' β α τ * s' - sin τ * clairaut β α * a')]

/-- The velocity if the azimuth and the arc move. -/
theorem hasDerivAt_ray (hf : f < 1) {a s : ℝ → ℝ} {a' s' x : ℝ} (ha : HasDerivAt a a' x)
    (hs : HasDerivAt s s' x) :
    HasDerivAt (fun x => ray f β l (a x) (s x)) (rayRate f β l (a x) (s x) a' s') x := by
  have hA := (hasDerivAt_twist (β := β) (ecc_lt_one hf) ha hs).const_add l
  have hX : HasDerivAt (fun x => fore β (a x) (s x)) ((-(sin (s x) * cos β) -
      cos (s x) * (cos (a x) * sin β)) * s' + sin (s x) * (sin (a x) * sin β) * a') x := by
    unfold fore
    exact ((hs.cos.mul_const (cos β)).fun_sub
      (hs.sin.fun_mul (ha.cos.mul_const (sin β)))).congr_deriv (by ring)
  have hY : HasDerivAt (fun x => side (a x) (s x))
      (cos (s x) * sin (a x) * s' + sin (s x) * cos (a x) * a') x := by
    unfold side
    exact (hs.sin.fun_mul ha.sin).congr_deriv (by ring)
  refine hasDerivAt_space fun i => ?_
  fin_cases i
  · refine ((hX.fun_mul hA.cos).fun_sub (hY.fun_mul hA.sin)).congr_deriv ?_
    simp only [rayRate, foreRate, sideRate, twistRate]
    simp
    ring
  · refine ((hX.fun_mul hA.sin).fun_add (hY.fun_mul hA.cos)).congr_deriv ?_
    simp only [rayRate, foreRate, sideRate, twistRate]
    simp
    ring
  · exact (hasDerivAt_rise ha hs).const_mul (1 - f)

/-- **The first fundamental form.** The change of the length and the change of the azimuth are
perpendicular to each other. -/
theorem norm_sq_rayRate (hf : f < 1) (α τ a' s' : ℝ) : ‖rayRate f β l α τ a' s'‖ ^ 2 =
    (vel (ecc f) β α τ * s' + clairaut β α * shear (ecc f) β α τ * a') ^ 2 +
      (field (ecc f) β α τ * a') ^ 2 := by
  have he : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  have hτ := sin_sq_add_cos_sq τ
  have hα := sin_sq_add_cos_sq α
  have hβ := sin_sq_add_cos_sq β
  have hA := sin_sq_add_cos_sq (l + twist (ecc f) β α τ)
  have hv := vel_pos (β := β) (α := α) (τ := τ) (ecc_lt_one hf)
  have hq := vel_sq (β := β) (α := α) (τ := τ) (ecc_lt_one hf)
  have hr := rise_sq (β := β) (α := α) (τ := τ)
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_three]
  simp only [rayRate, Real.norm_eq_abs, sq_abs]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons]
  -- The products of the vectors of the turning frame
  have p1 : (-(sin τ * cos β) - cos τ * (cos α * sin β)) ^ 2 + (cos τ * sin α) ^ 2 +
      rise' β α τ ^ 2 = 1 := by
    unfold rise'
    linear_combination (cos β ^ 2 + sin β ^ 2) * hτ + cos τ ^ 2 * hα +
      (cos α ^ 2 * cos τ ^ 2 - cos τ ^ 2 + 1) * hβ
  have p2 : (sin α * sin β) ^ 2 + cos α ^ 2 + clairaut β α ^ 2 = 1 := by
    unfold clairaut
    linear_combination (cos β ^ 2 + sin β ^ 2) * hα + (1 - cos α ^ 2) * hβ
  have p3 : (-(sin τ * cos β) - cos τ * (cos α * sin β)) * (sin α * sin β) +
      cos τ * sin α * cos α - rise' β α τ * clairaut β α = 0 := by
    unfold rise' clairaut
    linear_combination (-(cos α * cos τ * sin α)) * hβ
  have p4 : fore β α τ * (cos τ * sin α) -
      side α τ * (-(sin τ * cos β) - cos τ * (cos α * sin β)) = clairaut β α := by
    unfold fore side clairaut
    linear_combination (cos β * sin α) * hτ
  have p5 : fore β α τ * cos α - side α τ * (sin α * sin β) = rise' β α τ := by
    unfold fore side rise'
    linear_combination (-(sin β * sin τ)) * hα
  have p6 := fore_sq β α τ
  unfold foreRate sideRate
  generalize hT : twistRate (ecc f) β α τ a' s' = T
  have key : s' ^ 2 + sin τ ^ 2 * a' ^ 2 -
      ecc f * (rise' β α τ * s' - sin τ * clairaut β α * a') ^ 2 +
      2 * T * (clairaut β α * s' + rise' β α τ * sin τ * a') +
      T ^ 2 * (clairaut β α ^ 2 + rise' β α τ ^ 2) =
      (vel (ecc f) β α τ * s' + clairaut β α * shear (ecc f) β α τ * a') ^ 2 +
      (field (ecc f) β α τ * a') ^ 2 := by
    rw [← hT]
    unfold twistRate field
    have h1 : 1 + vel (ecc f) β α τ ≠ 0 := by positivity
    have hq' : vel (ecc f) β α τ ^ 2 = 1 - ecc f * (clairaut β α ^ 2 + rise' β α τ ^ 2) := by
      rw [hq]; linear_combination ecc f * hr
    generalize vel (ecc f) β α τ = w at *
    generalize clairaut β α = S at *
    generalize rise' β α τ = q at *
    generalize shear (ecc f) β α τ = η at *
    generalize ecc f = e at *
    generalize sin τ = s at *
    field_simp
    linear_combination (S ^ 2 * e * s' ^ 2 + 2 * S * a' * e * q * s * s' - 2 * S * a' * η * s' * w -
      2 * S * a' * η * s' + a' ^ 2 * e * q ^ 2 * s ^ 2 - 2 * a' ^ 2 * η * q * s * w -
      2 * a' ^ 2 * η * q * s - a' ^ 2 * s ^ 2 * w ^ 2 - 2 * a' ^ 2 * s ^ 2 * w - a' ^ 2 * s ^ 2 -
      s' ^ 2 * w ^ 2 - 2 * s' ^ 2 * w - s' ^ 2) * hq'
  rw [← key]
  clear key hT
  rw [mul_pow (1 - f), he]
  generalize ecc f = e at *
  generalize rise' β α τ = q at *
  generalize clairaut β α = S at *
  generalize rise β α τ = z at *
  linear_combination (((-(sin τ * cos β) - cos τ * (cos α * sin β)) * s' +
    sin τ * (sin α * sin β) * a' - T * side α τ) ^ 2 + (cos τ * sin α * s' + sin τ * cos α * a' +
    T * fore β α τ) ^ 2) * hA + s' ^ 2 * p1 + (sin τ * a') ^ 2 * p2 + 2 * s' * a' * sin τ * p3 +
    2 * T * s' * p4 + 2 * T * sin τ * a' * p5 + T ^ 2 * p6 - T ^ 2 * hr

end space

/-! ### The distance between neighboring geodesics -/

section jacobi

variable {e β α : ℝ}

lemma hasDerivAt_vel_arc (he : e < 1) (τ : ℝ) : HasDerivAt (vel e β α)
    (e * rise β α τ * rise' β α τ / vel e β α τ) τ :=
  (hasDerivAt_vel (β := β) he (hasDerivAt_const τ α) (hasDerivAt_id' τ)).congr_deriv (by ring)

lemma hasDerivAt_rise_arc (τ : ℝ) : HasDerivAt (rise β α) (rise' β α τ) τ :=
  (hasDerivAt_rise (β := β) (hasDerivAt_const τ α) (hasDerivAt_id' τ)).congr_deriv (by ring)

lemma hasDerivAt_rise'_arc (τ : ℝ) : HasDerivAt (rise' β α) (-rise β α τ) τ :=
  (hasDerivAt_rise' (β := β) (hasDerivAt_const τ α) (hasDerivAt_id' τ)).congr_deriv (by ring)

lemma hasDerivAt_reach_arc (τ : ℝ) : HasDerivAt (reach e β α) (vel e β α τ) τ :=
  (hasStrictDerivAt_integral (continuous_vel' α) τ).hasDerivAt

/-- The derivative of `field` with respect to the length is `field'`. -/
lemma hasDerivAt_field (he : e < 1) (τ : ℝ) :
    HasDerivAt (field e β α) (vel e β α τ * field' e β α τ) τ := by
  refine (((hasDerivAt_vel_arc he τ).fun_mul (hasDerivAt_sin τ)).fun_add
    ((hasDerivAt_rise'_arc τ).fun_mul (hasDerivAt_shear he τ))).congr_deriv ?_
  have := vel_pos (β := β) (α := α) (τ := τ) he
  unfold field'
  field_simp
  ring

/-- **The Jacobi equation.** The curvature is `(1 - e) / w ^ 4`. -/
lemma hasDerivAt_field' (he : e < 1) (τ : ℝ) :
    HasDerivAt (field' e β α) (-((1 - e) / vel e β α τ ^ 3 * field e β α τ)) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq (β := β) (α := α) (τ := τ) he
  refine ((hasDerivAt_cos τ).fun_sub (((hasDerivAt_rise_arc τ).fun_mul
    (hasDerivAt_shear he τ)).fun_div (hasDerivAt_vel_arc he τ) hv.ne')).congr_deriv ?_
  unfold field
  field_simp
  linear_combination (-(sin τ * vel e β α τ + rise' β α τ * shear e β α τ)) * hq

lemma reach_zero : reach e β α 0 = 0 := by simp [reach]

lemma shear_zero : shear e β α 0 = 0 := by simp [shear]

lemma twist_zero : twist e β α 0 = 0 := by simp [twist]

lemma field_zero : field e β α 0 = 0 := by simp [field, shear_zero]

lemma field'_zero : field' e β α 0 = 1 := by simp [field', shear_zero]

lemma strictMono_reach (he : e < 1) : StrictMono (reach e β α) :=
  strictMono_of_hasDerivAt_pos hasDerivAt_reach_arc fun _ => vel_pos he

lemma one_le_vel (he : e ≤ 0) (τ : ℝ) : 1 ≤ vel e β α τ := by
  refine le_sqrt_of_sq_le ?_
  have := rise_sq_le (β := β) (α := α) (τ := τ)
  nlinarith

lemma vel_le {b : ℝ} (he : e ≤ 0) (hb : 0 ≤ b) (hb2 : b ^ 2 = 1 - e) (τ : ℝ) : vel e β α τ ≤ b := by
  refine sqrt_le_iff.2 ⟨hb, ?_⟩
  nlinarith [sq_nonneg (rise β α τ)]

/-- A function with a derivative that is not negative grows. -/
lemma le_of_hasDerivAt_nonneg {F F' : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v)
    (h : ∀ t, HasDerivAt F (F' t) t) (h0 : ∀ t ∈ Ioo u v, 0 ≤ F' t) : F u ≤ F v := by
  have hm : MonotoneOn F (Icc u v) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc u v)
      (fun t _ => (h t).continuousAt.continuousWithinAt)
      (fun t _ => (h t).differentiableAt.differentiableWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(h t).deriv]
    exact h0 t ht
  exact hm (left_mem_Icc.2 huv) (right_mem_Icc.2 huv) huv

/-- Comparison with the sphere of the smallest curvature. -/
lemma field_le {b τ : ℝ} (he : e ≤ 0) (hb : 0 < b) (hb2 : b ^ 2 = 1 - e) (hτ : 0 ≤ τ)
    (hr : reach e β α τ ≤ π * b) (hm : ∀ t ∈ Icc 0 τ, 0 ≤ field e β α t) :
    field e β α τ ≤ b * sin (reach e β α τ / b) := by
  have he' : e < 1 := by linarith
  set R := reach e β α τ
  have key : ∀ t, HasDerivAt (fun t =>
      (cos (reach e β α t / b) - field' e β α t) * (b * sin ((R - reach e β α t) / b)) +
      (b * sin (reach e β α t / b) - field e β α t) * cos ((R - reach e β α t) / b))
      (sin ((R - reach e β α t) / b) * field e β α t * (b ^ 4 - vel e β α t ^ 4) /
        (b * vel e β α t ^ 3)) t := by
    intro t
    have hv := vel_pos (β := β) (α := α) (τ := t) he'
    have h1 := (hasDerivAt_reach_arc (e := e) (β := β) (α := α) t).div_const b
    have h2 := ((hasDerivAt_reach_arc (e := e) (β := β) (α := α) t).const_sub R).div_const b
    refine (((h1.cos.fun_sub (hasDerivAt_field' he' t)).fun_mul (h2.sin.const_mul b)).fun_add
      (((h1.sin.const_mul b).fun_sub (hasDerivAt_field he' t)).fun_mul h2.cos)).congr_deriv ?_
    rw [← hb2]
    field_simp
    ring
  have h := le_of_hasDerivAt_nonneg hτ key fun t ht => by
    have hv := vel_pos (β := β) (α := α) (τ := t) he'
    have hv1 := vel_le (β := β) (α := α) he hb.le hb2 t
    have h1 : reach e β α t ≤ R := (strictMono_reach he').monotone ht.2.le
    have h2 : 0 ≤ reach e β α t := by
      have := (strictMono_reach (β := β) (α := α) he').monotone ht.1.le
      rwa [reach_zero] at this
    have h3 : 0 ≤ sin ((R - reach e β α t) / b) := by
      refine sin_nonneg_of_nonneg_of_le_pi (div_nonneg (by linarith) hb.le) ?_
      rw [div_le_iff₀ hb]; linarith
    have h4 : vel e β α t ^ 4 ≤ b ^ 4 := pow_le_pow_left₀ hv.le hv1 4
    exact div_nonneg (mul_nonneg (mul_nonneg h3 (hm t ⟨ht.1.le, ht.2.le⟩)) (by linarith))
      (by positivity)
  simp only [reach_zero, field_zero, field'_zero, zero_div, cos_zero, sin_zero, sub_self, zero_mul,
    mul_zero, zero_add, sub_zero] at h
  change 0 ≤ (cos (R / b) - field' e β α τ) * (b * sin ((R - R) / b)) +
    (b * sin (R / b) - field e β α τ) * cos ((R - R) / b) at h
  simp only [sub_self, zero_div, sin_zero, cos_zero, mul_zero, mul_one, zero_add] at h
  linarith

/-- Comparison with the sphere of the largest curvature. -/
lemma le_field {b τ : ℝ} (he : e ≤ 0) (hb : 0 < b) (hb2 : b ^ 2 = 1 - e) (hτ : 0 ≤ τ)
    (hr : b * reach e β α τ ≤ π) (hm : ∀ t ∈ Icc 0 τ, 0 ≤ field e β α t) :
    sin (b * reach e β α τ) / b ≤ field e β α τ := by
  have he' : e < 1 := by linarith
  set R := reach e β α τ
  have key : ∀ t, HasDerivAt (fun t =>
      (field' e β α t - cos (b * reach e β α t)) * (sin (b * (R - reach e β α t)) / b) +
      (field e β α t - sin (b * reach e β α t) / b) * cos (b * (R - reach e β α t)))
      (b * sin (b * (R - reach e β α t)) * field e β α t * (vel e β α t ^ 4 - 1) /
        vel e β α t ^ 3) t := by
    intro t
    have hv := vel_pos (β := β) (α := α) (τ := t) he'
    have h1 := (hasDerivAt_reach_arc (e := e) (β := β) (α := α) t).const_mul b
    have h2 := ((hasDerivAt_reach_arc (e := e) (β := β) (α := α) t).const_sub R).const_mul b
    refine ((((hasDerivAt_field' he' t).fun_sub h1.cos).fun_mul (h2.sin.div_const b)).fun_add
      (((hasDerivAt_field he' t).fun_sub (h1.sin.div_const b)).fun_mul h2.cos)).congr_deriv ?_
    rw [← hb2]
    field_simp
    ring
  have h := le_of_hasDerivAt_nonneg hτ key fun t ht => by
    have hv := vel_pos (β := β) (α := α) (τ := t) he'
    have hv1 := one_le_vel (β := β) (α := α) he t
    have h1 : reach e β α t ≤ R := (strictMono_reach he').monotone ht.2.le
    have h2 : 0 ≤ reach e β α t := by
      have := (strictMono_reach (β := β) (α := α) he').monotone ht.1.le
      rwa [reach_zero] at this
    have h3 : 0 ≤ sin (b * (R - reach e β α t)) := by
      refine sin_nonneg_of_nonneg_of_le_pi (mul_nonneg hb.le (by linarith)) ?_
      nlinarith
    have h4 : 1 ≤ vel e β α t ^ 4 := one_le_pow₀ hv1
    exact div_nonneg (mul_nonneg (mul_nonneg (mul_nonneg hb.le h3) (hm t ⟨ht.1.le, ht.2.le⟩))
      (by linarith)) (by positivity)
  simp only [reach_zero, field_zero, field'_zero, zero_div, cos_zero, sin_zero, sub_self, zero_mul,
    mul_zero, add_zero, sub_zero] at h
  change 0 ≤ (field' e β α τ - cos (b * R)) * (sin (b * (R - R)) / b) +
    (field e β α τ - sin (b * R) / b) * cos (b * (R - R)) at h
  simp only [sub_self, zero_div, sin_zero, cos_zero, mul_zero, mul_one, zero_add] at h
  linarith

/-- Up to the length `π / b` there is no conjugate point. -/
lemma field_nonneg {b τ : ℝ} (he : e ≤ 0) (hb : 0 < b) (hb2 : b ^ 2 = 1 - e)
    (hr : b * reach e β α τ ≤ π) : ∀ t ∈ Icc 0 τ, 0 ≤ field e β α t := by
  have he' : e < 1 := by linarith
  have hc : Continuous (field e β α) :=
    continuous_iff_continuousAt.2 fun t => (hasDerivAt_field he' t).continuousAt
  by_contra hcon
  push Not at hcon
  obtain ⟨t₀, ht₀, hneg⟩ := hcon
  set A := {t | t ∈ Icc 0 τ ∧ field e β α t < 0} with hA
  have hne : A.Nonempty := ⟨t₀, ht₀, hneg⟩
  have hbd : BddBelow A := ⟨0, fun t ht => ht.1.1⟩
  set s := sInf A
  have hs0 : 0 ≤ s := le_csInf hne fun t ht => ht.1.1
  have hsτ : s ≤ τ := (csInf_le hbd ⟨ht₀, hneg⟩).trans ht₀.2
  have before : ∀ t ∈ Ico 0 s, 0 ≤ field e β α t := fun t ht => by
    by_contra h
    exact notMem_of_lt_csInf ht.2 hbd ⟨⟨ht.1, ht.2.le.trans hsτ⟩, not_le.1 h⟩
  have at_s : 0 ≤ field e β α s := by
    rcases hs0.eq_or_lt with h | h
    · rw [← h, field_zero]
    · refine ge_of_tendsto (hc.tendsto s |>.mono_left (nhdsWithin_le_nhds (s := Iio s))) ?_
      filter_upwards [Ico_mem_nhdsLT h] with t ht using before t ht
  have upto : ∀ t ∈ Icc 0 s, 0 ≤ field e β α t := fun t ht => by
    rcases ht.2.eq_or_lt with h | h
    · rw [h]; exact at_s
    · exact before t ⟨ht.1, h⟩
  have hrs : reach e β α s ≤ reach e β α τ := (strictMono_reach he').monotone hsτ
  -- Immediately after `s` the function is not negative
  have after : ∀ᶠ t in 𝓝[>] s, t ∈ Icc 0 τ → 0 ≤ field e β α t := by
    rcases hs0.eq_or_lt with h | h
    · have h1 := (hasDerivAt_field (β := β) (α := α) he' 0).tendsto_slope_zero_right
      rw [field'_zero, mul_one] at h1
      have h2 := h1.eventually (lt_mem_nhds (vel_pos (β := β) (α := α) (τ := 0) he'))
      rw [← h]
      filter_upwards [h2, self_mem_nhdsWithin] with t ht ht' _
      rw [zero_add, field_zero, sub_zero, smul_eq_mul] at ht
      have : 0 < t⁻¹ := inv_pos.2 ht'
      exact ((mul_pos_iff_of_pos_left this).1 ht).le
    · rcases hsτ.eq_or_lt with h' | h'
      · filter_upwards [self_mem_nhdsWithin] with t ht ht'
        exact absurd (h' ▸ ht'.2) (not_le.2 ht)
      · have h1 : reach e β α s < reach e β α τ := strictMono_reach he' h'
        have h2 : 0 < reach e β α s := by
          have := strictMono_reach (β := β) (α := α) he' h
          rwa [reach_zero] at this
        have h3 := le_field he hb hb2 hs0 (by nlinarith) upto
        have h4 : 0 < sin (b * reach e β α s) / b :=
          div_pos (sin_pos_of_pos_of_lt_pi (by positivity) (by nlinarith)) hb
        have h5 := (hc.tendsto s).eventually (lt_mem_nhds (h4.trans_le h3))
        filter_upwards [nhdsWithin_le_nhds h5] with t ht _ using ht.le
  obtain ⟨u, hu, hu'⟩ := (mem_nhdsGT_iff_exists_Ioo_subset).1 after
  obtain ⟨t, ht, htu⟩ := exists_lt_of_csInf_lt hne hu
  have hts : s < t := by
    refine (csInf_le hbd ht).lt_of_ne fun h => ?_
    rw [← h] at ht
    exact absurd at_s (not_le.2 ht.2)
  exact absurd (hu' ⟨hts, htu⟩ ht.1) (not_le.2 ht.2)

/-- Up to the length `π / b` neighboring geodesics are not farther apart than on a sphere with the radius
`b`. -/
theorem field_mem {b τ : ℝ} (he : e ≤ 0) (hb : 1 ≤ b) (hb2 : b ^ 2 = 1 - e) (hτ : 0 ≤ τ)
    (h0 : 0 ≤ reach e β α τ) (hr : b * reach e β α τ ≤ π) :
    0 ≤ field e β α τ ∧ field e β α τ ≤ b * sin (reach e β α τ / b) := by
  have hb0 : 0 < b := by linarith
  have h := field_nonneg (β := β) (α := α) he hb0 hb2 (τ := τ) hr
  exact ⟨h τ ⟨hτ, le_rfl⟩, field_le he hb0 hb2 hτ (by nlinarith [pi_pos]) h⟩

end jacobi

end Crossings
