import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Periodic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Geodesics on an ellipsoid of revolution

The equatorial radius is the unit of length. The ellipsoid has the flattening `f` and the polar
semi-axis `1 - f`. Everything about it enters through the number `e = f (2 - f)`, the square of its
eccentricity.

A geodesic belongs to a great circle on the unit sphere. Let the great circle cross the equator to
the north with the azimuth `α`, let `S = sin α` and `C = cos α`, and let `σ` be the arc from there.
Its points are `(cos σ, S sin σ, C sin σ)`. The geodesic has the points of the great circle, turned
around the polar axis by the small angle `-e S ∫ 1/(1 + w)` and compressed in the direction of this
axis. The number `w = √(1 - e D)` with `D = 1 - (C sin σ)²` is its speed with respect to `σ`.
-/

open Real Set intervalIntegral

namespace Crossings

/-! ### Functions of the arc -/

/-- The square of the cosine of the reduced latitude. -/
noncomputable def dd (C σ : ℝ) : ℝ := 1 - (C * sin σ) ^ 2

/-- The speed `w` with respect to the arc on the sphere. -/
noncomputable def ww (e C σ : ℝ) : ℝ := √(1 - e * dd C σ)

/-- The length from the equator to the arc `σ`. -/
noncomputable def len (e C σ : ℝ) : ℝ := ∫ t in (0 : ℝ)..σ, ww e C t

/-- The integral in the difference between the longitudes on the sphere and on the ellipsoid. -/
noncomputable def lag (e C σ : ℝ) : ℝ := ∫ t in (0 : ℝ)..σ, 1 / (1 + ww e C t)

/-- The longitude from the equator to the arc `σ`. -/
noncomputable def lon (e S C σ : ℝ) : ℝ := ∫ t in (0 : ℝ)..σ, S * ww e C t / dd C t

/-- The length `H` of half a revolution. -/
noncomputable def half (e C : ℝ) : ℝ := len e C π

/-- The longitude `P` of half a revolution. -/
noncomputable def turn (e S C : ℝ) : ℝ := π - e * S * lag e C π

section basic

variable {e S C σ : ℝ}

lemma dd_le_one : dd C σ ≤ 1 := by unfold dd; nlinarith [sq_nonneg (C * sin σ)]

lemma dd_eq (h : S ^ 2 + C ^ 2 = 1) : dd C σ = S ^ 2 + (C * cos σ) ^ 2 := by
  unfold dd; nlinarith [sin_sq_add_cos_sq σ]

lemma dd_eq' (h : S ^ 2 + C ^ 2 = 1) : dd C σ = cos σ ^ 2 + (S * sin σ) ^ 2 := by
  unfold dd; nlinarith [sin_sq_add_cos_sq σ]

lemma sq_le_dd (h : S ^ 2 + C ^ 2 = 1) : S ^ 2 ≤ dd C σ := by
  rw [dd_eq h]; nlinarith [sq_nonneg (C * cos σ)]

lemma dd_nonneg (h : S ^ 2 + C ^ 2 = 1) : 0 ≤ dd C σ := (sq_nonneg S).trans (sq_le_dd h)

lemma dd_pos (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) : 0 < dd C σ :=
  (pow_pos hS 2).trans_le (sq_le_dd h)

/-- The number under the root is positive on every ellipsoid. -/
lemma root_pos (h : S ^ 2 + C ^ 2 = 1) (he : e < 1) : 0 < 1 - e * dd C σ := by
  have h0 := dd_nonneg (σ := σ) h
  have h1 := dd_le_one (C := C) (σ := σ)
  rcases le_total 0 e with h2 | h2
  · nlinarith
  · nlinarith

lemma ww_pos (h : S ^ 2 + C ^ 2 = 1) (he : e < 1) : 0 < ww e C σ := sqrt_pos.2 (root_pos h he)

lemma ww_nonneg : 0 ≤ ww e C σ := sqrt_nonneg _

lemma ww_sq (h : S ^ 2 + C ^ 2 = 1) (he : e < 1) : ww e C σ ^ 2 = 1 - e * dd C σ :=
  sq_sqrt (root_pos h he).le

lemma continuous_dd : Continuous (dd C) := by unfold dd; fun_prop

lemma continuous_ww : Continuous (ww e C) := by
  unfold ww; exact (continuous_const.sub (continuous_const.mul continuous_dd)).sqrt

lemma continuous_lag_rate : Continuous fun t => 1 / (1 + ww e C t) :=
  continuous_const.div (continuous_const.add continuous_ww) fun t => by
    have := ww_nonneg (e := e) (C := C) (σ := t); positivity

lemma continuous_lon_rate (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) :
    Continuous fun t => S * ww e C t / dd C t := by
  rcases hS.eq_or_lt with h0 | h0
  · subst h0; simpa using (continuous_const : Continuous fun _ : ℝ => (0 : ℝ))
  · exact (continuous_const.mul continuous_ww).div continuous_dd fun t => (dd_pos h h0).ne'

lemma dd_add_pi : dd C (σ + π) = dd C σ := by unfold dd; rw [sin_add_pi]; ring

lemma ww_add_pi : ww e C (σ + π) = ww e C σ := by unfold ww; rw [dd_add_pi]

lemma ww_periodic : Function.Periodic (ww e C) π := fun _ => ww_add_pi

end basic

/-! ### Integrals of functions that repeat after half a revolution -/

/-- The derivative of an integral with a variable upper limit. -/
lemma hasStrictDerivAt_integral {h : ℝ → ℝ} (hc : Continuous h) (x : ℝ) :
    HasStrictDerivAt (fun u => ∫ t in (0 : ℝ)..u, h t) (h x) x :=
  intervalIntegral.integral_hasStrictDerivAt_right (hc.intervalIntegrable _ _)
    (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt

/-- An integral over `n` half revolutions and a rest. -/
lemma integral_half_turns {h : ℝ → ℝ} (hc : Continuous h) (hp : Function.Periodic h π) (n : ℤ)
    (x : ℝ) : ∫ t in (0 : ℝ)..n * π + x, h t = n * (∫ t in (0 : ℝ)..π, h t) + ∫ t in (0 : ℝ)..x, h t := by
  have hi : ∀ a b, IntervalIntegrable h MeasureTheory.volume a b := fun a b =>
    hc.intervalIntegrable a b
  have h1 := hp.intervalIntegral_add_zsmul_eq n x hi
  have h2 := hp.intervalIntegral_add_eq x 0
  have h3 := integral_add_adjacent_intervals (hi 0 x) (hi x (x + n • π))
  rw [h1, h2, zero_add, zsmul_eq_mul, zsmul_eq_mul] at h3
  rw [add_comm (n * π) x, ← h3]; ring

section shifts

variable {e S C : ℝ}

lemma len_shift (n : ℤ) (x : ℝ) : len e C (n * π + x) = n * half e C + len e C x :=
  integral_half_turns continuous_ww ww_periodic n x

lemma lag_shift (n : ℤ) (x : ℝ) : lag e C (n * π + x) = n * lag e C π + lag e C x :=
  integral_half_turns continuous_lag_rate (fun t => by simp only [ww_add_pi]) n x

lemma lon_shift (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (n : ℤ) (x : ℝ) :
    lon e S C (n * π + x) = n * lon e S C π + lon e S C x :=
  integral_half_turns (continuous_lon_rate h hS) (fun t => by simp only [ww_add_pi, dd_add_pi]) n x

lemma hasDerivAt_len (σ : ℝ) : HasDerivAt (len e C) (ww e C σ) σ :=
  (hasStrictDerivAt_integral continuous_ww σ).hasDerivAt

lemma hasDerivAt_lag (σ : ℝ) : HasDerivAt (lag e C) (1 / (1 + ww e C σ)) σ :=
  (hasStrictDerivAt_integral continuous_lag_rate σ).hasDerivAt

lemma hasDerivAt_lon (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (σ : ℝ) :
    HasDerivAt (lon e S C) (S * ww e C σ / dd C σ) σ :=
  (hasStrictDerivAt_integral (continuous_lon_rate h hS) σ).hasDerivAt

lemma len_zero : len e C 0 = 0 := by simp [len]

lemma lag_zero : lag e C 0 = 0 := by simp [lag]

lemma lon_zero : lon e S C 0 = 0 := by simp [lon]

lemma strictMono_len (h : S ^ 2 + C ^ 2 = 1) (he : e < 1) : StrictMono (len e C) :=
  strictMono_of_hasDerivAt_pos hasDerivAt_len fun _ => ww_pos h he

lemma len_sub (u v : ℝ) : len e C v - len e C u = ∫ t in u..v, ww e C t := by
  have hi : ∀ a b, IntervalIntegrable (ww e C) MeasureTheory.volume a b := fun a b =>
    continuous_ww.intervalIntegrable a b
  have := integral_add_adjacent_intervals (hi 0 u) (hi u v)
  unfold len; linarith

lemma half_pos (h : S ^ 2 + C ^ 2 = 1) (he : e < 1) : 0 < half e C := by
  have := strictMono_len h he pi_pos
  rwa [len_zero] at this

end shifts

/-! ### Longitudes -/

section longitudes

variable {e S C : ℝ}

/-- The longitude on the sphere. -/
noncomputable def sphereLon (S C σ : ℝ) : ℝ := ∫ t in (0 : ℝ)..σ, S / dd C t

lemma continuous_sphere_rate (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) :
    Continuous fun t => S / dd C t :=
  continuous_const.div continuous_dd fun _ => (dd_pos h hS).ne'

lemma hasDerivAt_sphereLon (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (σ : ℝ) :
    HasDerivAt (sphereLon S C) (S / dd C σ) σ :=
  (hasStrictDerivAt_integral (continuous_sphere_rate h hS) σ).hasDerivAt

lemma hasDerivAt_dd (σ : ℝ) : HasDerivAt (dd C) (-(2 * C ^ 2 * sin σ * cos σ)) σ := by
  have := (((hasDerivAt_sin σ).const_mul C).fun_pow 2).const_sub 1
  refine this.congr_deriv ?_
  push_cast; ring

/-- The great circle in polar coordinates of the plane of the equator. -/
lemma sphere_polar (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (σ : ℝ) :
    cos σ = √(dd C σ) * cos (sphereLon S C σ) ∧
      S * sin σ = √(dd C σ) * sin (sphereLon S C σ) := by
  -- Both components in a frame that turns with the longitude are constant
  let l := sphereLon S C
  have hl : ∀ x, HasDerivAt l (S / dd C x) x := hasDerivAt_sphereLon h hS
  have hr : ∀ x, HasDerivAt (fun x => √(dd C x)) (-(2 * C ^ 2 * sin x * cos x) / (2 * √(dd C x))) x :=
    fun x => (hasDerivAt_dd x).sqrt (dd_pos h hS).ne'
  have key : ∀ x, HasDerivAt (fun x => (cos x * cos (l x) + S * sin x * sin (l x)) / √(dd C x)) 0 x ∧
      HasDerivAt (fun x => (S * sin x * cos (l x) - cos x * sin (l x)) / √(dd C x)) 0 x := by
    intro x
    have hd := dd_pos (σ := x) h hS
    have hq := sq_sqrt hd.le
    have hq0 : 0 < √(dd C x) := sqrt_pos.2 hd
    have hde : √(dd C x) ^ 2 = S ^ 2 + (C * cos x) ^ 2 := by rw [hq, dd_eq h]
    have hde' : √(dd C x) ^ 2 = 1 - (C * sin x) ^ 2 := by rw [hq]; rfl
    have hsinl := (hl x).sin
    have hcosl := (hl x).cos
    have a := (((hasDerivAt_cos x).fun_mul hcosl).fun_add
      (((hasDerivAt_sin x).const_mul S).fun_mul hsinl)).fun_div (hr x) hq0.ne'
    have b := ((((hasDerivAt_sin x).const_mul S).fun_mul hcosl).fun_sub
      ((hasDerivAt_cos x).fun_mul hsinl)).fun_div (hr x) hq0.ne'
    generalize √(dd C x) = q at hq hq0 hde hde' a b ⊢
    rw [← hq] at a b
    constructor
    · refine a.congr_deriv ?_
      field_simp
      linear_combination (-sin x * cos (l x)) * hde + (S * cos x * sin (l x)) * hde'
    · refine b.congr_deriv ?_
      field_simp
      linear_combination (S * cos x * cos (l x)) * hde' + (sin x * sin (l x)) * hde
  -- Their values at the equator are 1 and 0
  have h0 : √(dd C 0) = 1 := by simp [dd]
  have hl0 : l 0 = 0 := by simp [l, sphereLon]
  have c1 := is_const_of_deriv_eq_zero (fun x => (key x).1.differentiableAt)
    (fun x => (key x).1.deriv) σ 0
  have c2 := is_const_of_deriv_eq_zero (fun x => (key x).2.differentiableAt)
    (fun x => (key x).2.deriv) σ 0
  have hq0 : √(dd C σ) ≠ 0 := (sqrt_pos.2 (dd_pos h hS)).ne'
  simp only [h0, hl0, cos_zero, sin_zero, mul_zero, mul_one, add_zero, sub_zero, div_one]
    at c1 c2
  rw [div_eq_iff hq0] at c1 c2
  have h1 := sin_sq_add_cos_sq (l σ)
  constructor
  · linear_combination (cos (l σ)) * c1 - (sin (l σ)) * c2 - (cos σ) * h1
  · linear_combination (sin (l σ)) * c1 + (cos (l σ)) * c2 - (S * sin σ) * h1

lemma sphereLon_zero : sphereLon S C 0 = 0 := by simp [sphereLon]

/-- Half a revolution on the sphere has the longitude `π`. -/
lemma sphereLon_pi (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) : sphereLon S C π = π := by
  have hmono : StrictMono (sphereLon S C) :=
    strictMono_of_hasDerivAt_pos (hasDerivAt_sphereLon h hS) fun t => div_pos hS (dd_pos h hS)
  have hcont : Continuous (sphereLon S C) :=
    continuous_iff_continuousAt.2 fun t => (hasDerivAt_sphereLon h hS t).continuousAt
  have hd : dd C π = 1 := by simp [dd]
  obtain ⟨hc, hs⟩ := sphere_polar h hS π
  rw [hd, sqrt_one, one_mul, cos_pi] at hc
  rw [hd, sqrt_one, one_mul, sin_pi, mul_zero] at hs
  have hpos : 0 < sphereLon S C π := by
    have := hmono pi_pos
    rwa [sphereLon_zero] at this
  have hle : sphereLon S C π ≤ π := by
    by_contra hlt
    push Not at hlt
    obtain ⟨x, hx, hxl⟩ := intermediate_value_Ioo pi_pos.le hcont.continuousOn
      ⟨by rw [sphereLon_zero]; exact pi_pos, hlt⟩
    have hs' := (sphere_polar h hS x).2
    rw [hxl, sin_pi, mul_zero] at hs'
    exact (mul_pos hS (sin_pos_of_pos_of_lt_pi hx.1 hx.2)).ne' hs'
  rcases hle.eq_or_lt with heq | hlt
  · exact heq
  · have := sin_pos_of_pos_of_lt_pi hpos hlt
    linarith

/-- The longitude on the ellipsoid lags behind the one on the sphere. -/
lemma lon_eq (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (he : e < 1) (σ : ℝ) :
    lon e S C σ = sphereLon S C σ - e * S * lag e C σ := by
  have key : ∀ x, HasDerivAt
      (fun x => lon e S C x - (sphereLon S C x - e * S * lag e C x)) 0 x := by
    intro x
    have h1 := hasDerivAt_lon (e := e) h hS.le x
    have h2 := hasDerivAt_sphereLon h hS x
    have h3 := (hasDerivAt_lag (e := e) (C := C) x).const_mul (e * S)
    refine (h1.fun_sub (h2.fun_sub h3)).congr_deriv ?_
    have hd := dd_pos (σ := x) h hS
    have hw := ww_pos (σ := x) h he
    have hq := ww_sq (σ := x) h he
    have h4 : 1 + ww e C x ≠ 0 := by positivity
    have h5 := hd.ne'
    generalize ww e C x = w at *
    generalize dd C x = D at *
    field_simp
    linear_combination S * hq
  have := is_const_of_deriv_eq_zero (fun x => (key x).differentiableAt) (fun x => (key x).deriv) σ 0
  simp only [lon_zero, sphereLon_zero, lag_zero] at this
  linarith

/-- The two descriptions of the longitude of half a revolution agree. -/
lemma turn_eq (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (he : e < 1) : turn e S C = lon e S C π := by
  rw [lon_eq h hS he, sphereLon_pi h hS]; rfl

end longitudes

/-! ### Geodesics in space -/

/-- Three-dimensional Euclidean space. -/
abbrev Space := EuclideanSpace ℝ (Fin 3)

/-- The square of the eccentricity. -/
noncomputable def ecc (f : ℝ) : ℝ := f * (2 - f)

lemma ecc_lt_one {f : ℝ} (hf : f < 1) : ecc f < 1 := by
  unfold ecc; nlinarith [sq_pos_of_pos (sub_pos.2 hf)]

lemma ecc_nonneg {f : ℝ} (h₀ : 0 ≤ f) (h₁ : f < 1) : 0 ≤ ecc f := by unfold ecc; nlinarith

/-- The ellipsoid of revolution with the equatorial radius `1` and the polar semi-axis `1 - f`. -/
def ellipsoid (f : ℝ) : Set Space := {x | x 0 ^ 2 + x 1 ^ 2 + (x 2 / (1 - f)) ^ 2 = 1}

/-- A geodesic is given by its azimuth and its longitude at a place where it crosses the equator.
The direction of travel does not matter, so it runs to the north and to the east there. The
azimuth `0` belongs to a meridian and the azimuth `π / 2` to the equator itself. -/
structure Geodesic where
  /-- The azimuth on the equator. -/
  azi : ℝ
  /-- The longitude on the equator. -/
  node : ℝ
  azi_nonneg : 0 ≤ azi
  azi_le : azi ≤ π / 2

namespace Geodesic

variable (g : Geodesic) (f : ℝ)

/-- The sine of the azimuth on the equator. -/
noncomputable def S : ℝ := sin g.azi

/-- The cosine of the azimuth on the equator. -/
noncomputable def C : ℝ := cos g.azi

lemma circle : g.S ^ 2 + g.C ^ 2 = 1 := sin_sq_add_cos_sq _

lemma S_nonneg : 0 ≤ g.S := sin_nonneg_of_nonneg_of_le_pi g.azi_nonneg (by linarith [g.azi_le, pi_pos])

lemma C_nonneg : 0 ≤ g.C := cos_nonneg_of_mem_Icc ⟨by linarith [g.azi_nonneg, pi_pos], g.azi_le⟩

/-- The angle by which the great circle is turned around the polar axis. -/
noncomputable def angle (σ : ℝ) : ℝ := g.node - ecc f * g.S * lag (ecc f) g.C σ

/-- The point of the geodesic at the arc `σ`. -/
noncomputable def point (σ : ℝ) : Space :=
  !₂[cos σ * cos (g.angle f σ) - g.S * sin σ * sin (g.angle f σ),
     cos σ * sin (g.angle f σ) + g.S * sin σ * cos (g.angle f σ),
     (1 - f) * (g.C * sin σ)]

/-- The length of the geodesic from the equator to the arc `σ`. -/
noncomputable def length (σ : ℝ) : ℝ := len (ecc f) g.C σ

@[simp] lemma point_zero (σ : ℝ) : g.point f σ 0 =
    cos σ * cos (g.angle f σ) - g.S * sin σ * sin (g.angle f σ) := rfl

@[simp] lemma point_one (σ : ℝ) : g.point f σ 1 =
    cos σ * sin (g.angle f σ) + g.S * sin σ * cos (g.angle f σ) := rfl

@[simp] lemma point_two (σ : ℝ) : g.point f σ 2 = (1 - f) * (g.C * sin σ) := rfl

/-- The geodesic lies on the ellipsoid. -/
theorem point_mem {f : ℝ} (hf : f < 1) (σ : ℝ) : g.point f σ ∈ ellipsoid f := by
  have h1 : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  simp only [ellipsoid, mem_ofPred_eq, point_zero, point_one, point_two]
  rw [mul_div_cancel_left₀ _ h1]
  have h2 := sin_sq_add_cos_sq (g.angle f σ)
  have h3 := sin_sq_add_cos_sq σ
  have h4 := g.circle
  linear_combination (cos σ ^ 2 + g.S ^ 2 * sin σ ^ 2) * h2 + sin σ ^ 2 * h4 + h3

end Geodesic

end Crossings
