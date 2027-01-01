import Crossings.Path
import Mathlib.Geometry.Euclidean.Angle.Unoriented.TriangleInequality
import Mathlib.MeasureTheory.Integral.IntervalAverage
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# A lower bound for the length of a curve

Let a curve stay in the belt in which the distance from the axis is at least `S`. Then its length is
at least `S` times the difference of the longitudes plus the change of a function `action` of the
latitude. For a segment of a geodesic with Clairaut's constant `S` both sides agree.
-/

open Real Set Filter Topology MeasureTheory

namespace Crossings

/-! ### Latitudes and longitudes -/

/-- The reduced latitude of a point. -/
noncomputable def lat (f : ℝ) (x : Space) : ℝ := arcsin (x 2 / (1 - f))

/-- The projection to the plane of the equator. -/
noncomputable def hor (x : Space) : EuclideanSpace ℝ (Fin 2) := !₂[x 0, x 1]

/-- The angle between the meridians of two points, between `0` and `π`. -/
noncomputable def apart (x y : Space) : ℝ := InnerProductGeometry.angle (hor x) (hor y)

/-- The rate of `action`. -/
noncomputable def slope (e S β : ℝ) : ℝ := √(1 - e * cos β ^ 2) * √(1 - S ^ 2 / cos β ^ 2)

/-- The part of the length that belongs to the change of the latitude. -/
noncomputable def action (e S β : ℝ) : ℝ := ∫ t in (0 : ℝ)..β, slope e S t

section points

variable {f : ℝ} {x y : Space}

lemma abs_height_le (hx : x ∈ ellipsoid f) : |x 2 / (1 - f)| ≤ 1 := by
  simp only [ellipsoid, mem_ofPred_eq] at hx
  rw [← sq_le_one_iff_abs_le_one]
  nlinarith [sq_nonneg (x 0), sq_nonneg (x 1)]

lemma sin_lat (hx : x ∈ ellipsoid f) : sin (lat f x) = x 2 / (1 - f) := by
  have := abs_le.1 (abs_height_le hx)
  exact sin_arcsin this.1 this.2

lemma lat_mem (x : Space) : lat f x ∈ Icc (-(π / 2)) (π / 2) := arcsin_mem_Icc _

lemma cos_lat_nonneg (x : Space) : 0 ≤ cos (lat f x) := cos_nonneg_of_mem_Icc (lat_mem x)

lemma cos_lat_sq (hx : x ∈ ellipsoid f) : cos (lat f x) ^ 2 = x 0 ^ 2 + x 1 ^ 2 := by
  have h1 := sin_sq_add_cos_sq (lat f x)
  rw [sin_lat hx] at h1
  simp only [ellipsoid, mem_ofPred_eq] at hx
  linarith

lemma norm_hor (hx : x ∈ ellipsoid f) : ‖hor x‖ = cos (lat f x) := by
  rw [EuclideanSpace.norm_eq, sqrt_eq_iff_mul_self_eq (by positivity) (cos_lat_nonneg x),
    Fin.sum_univ_two, ← sq, cos_lat_sq hx]
  simp [hor]

lemma cos_apart (hx : x ∈ ellipsoid f) (hy : y ∈ ellipsoid f) :
    cos (lat f x) * cos (lat f y) * cos (apart x y) = x 0 * y 0 + x 1 * y 1 := by
  have := InnerProductGeometry.cos_angle_mul_norm_mul_norm (hor x) (hor y)
  rw [norm_hor hx, norm_hor hy] at this
  rw [mul_comm, apart, this]
  simp [hor, PiLp.inner_apply, Fin.sum_univ_two, mul_comm]

lemma apart_nonneg (x y : Space) : 0 ≤ apart x y := InnerProductGeometry.angle_nonneg _ _

lemma apart_le (x y : Space) : apart x y ≤ π := InnerProductGeometry.angle_le_pi _ _

lemma apart_triangle (x y z : Space) : apart x z ≤ apart x y + apart y z :=
  InnerProductGeometry.angle_le_angle_add_angle _ _ _

/-- The chord between two points in terms of latitudes and longitudes. -/
lemma chord (hf : f < 1) (hx : x ∈ ellipsoid f) (hy : y ∈ ellipsoid f) : ‖x - y‖ ^ 2 =
    4 * sin ((lat f x - lat f y) / 2) ^ 2 * (1 - ecc f * cos ((lat f x + lat f y) / 2) ^ 2) +
      4 * (cos (lat f x) * cos (lat f y)) * sin (apart x y / 2) ^ 2 := by
  have hb : (1 - f) ≠ 0 := by linarith
  have h1 := cos_apart hx hy
  have h2 := cos_lat_sq hx
  have h3 := cos_lat_sq hy
  have h4 := sin_lat hx
  have h5 := sin_lat hy
  have hx2 : x 2 = (1 - f) * sin (lat f x) := by rw [h4]; field_simp
  have hy2 : y 2 = (1 - f) * sin (lat f y) := by rw [h5]; field_simp
  rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_three]
  simp only [PiLp.sub_apply, Real.norm_eq_abs, sq_abs]
  rw [hx2, hy2]
  have e1 : cos (lat f x) - cos (lat f y) =
      -2 * sin ((lat f x + lat f y) / 2) * sin ((lat f x - lat f y) / 2) := cos_sub_cos _ _
  have e2 : sin (lat f x) - sin (lat f y) =
      2 * sin ((lat f x - lat f y) / 2) * cos ((lat f x + lat f y) / 2) := sin_sub_sin _ _
  have e3 : cos (apart x y) = 1 - 2 * sin (apart x y / 2) ^ 2 := by
    have := cos_two_mul (apart x y / 2)
    rw [show 2 * (apart x y / 2) = apart x y by ring] at this
    rw [this]; linarith [sin_sq_add_cos_sq (apart x y / 2)]
  have e4 := sin_sq_add_cos_sq ((lat f x + lat f y) / 2)
  have hecc : ecc f = 1 - (1 - f) ^ 2 := by unfold ecc; ring
  rw [e3] at h1
  rw [hecc]
  have e5 : (x 0 - y 0) ^ 2 + (x 1 - y 1) ^ 2 = (cos (lat f x) - cos (lat f y)) ^ 2 +
      4 * (cos (lat f x) * cos (lat f y)) * sin (apart x y / 2) ^ 2 := by
    linear_combination (-1) * h2 - h3 + 2 * h1
  have e6 : ((1 - f) * sin (lat f x) - (1 - f) * sin (lat f y)) ^ 2 =
      (1 - f) ^ 2 * (sin (lat f x) - sin (lat f y)) ^ 2 := by ring
  rw [e5, e6, e1, e2]
  linear_combination (4 * sin ((lat f x - lat f y) / 2) ^ 2) * e4

end points

/-! ### The action -/

section action

variable {e S β : ℝ}

lemma slope_neg (t : ℝ) : slope e S (-t) = slope e S t := by unfold slope; rw [cos_neg]

lemma action_neg (β : ℝ) : action e S (-β) = -action e S β := integral_neg_arc slope_neg β

lemma slope_nonneg (t : ℝ) : 0 ≤ slope e S t := mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _)

lemma continuous_speed (e : ℝ) : Continuous fun t => √(1 - e * cos t ^ 2) := by fun_prop

lemma continuousAt_slope (h : S = 0 ∨ cos β ≠ 0) : ContinuousAt (slope e S) β := by
  unfold slope
  refine (continuous_speed e).continuousAt.mul ?_
  rcases h with h | h
  · subst h
    simpa using continuousAt_const
  · exact (continuousAt_const.sub (continuousAt_const.div
      (continuous_cos.continuousAt.pow 2) (pow_ne_zero 2 h))).sqrt

/-- Between two latitudes of the belt the cosine is not smaller than at the ends. -/
lemma le_cos_between {u v t : ℝ} (hu : u ∈ Icc (-(π / 2)) (π / 2)) (hv : v ∈ Icc (-(π / 2)) (π / 2))
    (ht : t ∈ uIcc u v) (hSu : S ≤ cos u) (hSv : S ≤ cos v) : S ≤ cos t := by
  have key : ∀ {u v t : ℝ}, u ∈ Icc (-(π / 2)) (π / 2) → v ∈ Icc (-(π / 2)) (π / 2) → u ≤ t → t ≤ v →
      min (cos u) (cos v) ≤ cos t := by
    intro u v t hu hv h1 h2
    rcases le_total 0 t with h | h
    · exact (min_le_right _ _).trans (cos_le_cos_of_nonneg_of_le_pi h (by linarith [hv.2, pi_pos]) h2)
    · refine (min_le_left _ _).trans ?_
      rw [← cos_neg u, ← cos_neg t]
      exact cos_le_cos_of_nonneg_of_le_pi (by linarith) (by linarith [hu.1, pi_pos]) (by linarith)
  rcases le_total u v with h | h
  · rw [uIcc_of_le h] at ht
    exact (le_min hSu hSv).trans (key hu hv ht.1 ht.2)
  · rw [uIcc_of_ge h] at ht
    exact (le_min hSv hSu).trans (key hv hu ht.1 ht.2)

lemma continuousOn_slope (hS : 0 ≤ S) {u v : ℝ} (hu : u ∈ Icc (-(π / 2)) (π / 2))
    (hv : v ∈ Icc (-(π / 2)) (π / 2)) (hSu : S ≤ cos u) (hSv : S ≤ cos v) :
    ContinuousOn (slope e S) (uIcc u v) := fun t ht => by
  refine (continuousAt_slope ?_).continuousWithinAt
  rcases hS.eq_or_lt with h | h
  · exact Or.inl h.symm
  · exact Or.inr (h.trans_le (le_cos_between hu hv ht hSu hSv)).ne'

lemma zero_mem_belt : (0 : ℝ) ∈ Icc (-(π / 2)) (π / 2) := ⟨by linarith [pi_pos], by positivity⟩

lemma intervalIntegrable_slope (hS : 0 ≤ S) (hS1 : S ≤ 1) {u : ℝ} (hu : u ∈ Icc (-(π / 2)) (π / 2))
    (hSu : S ≤ cos u) : IntervalIntegrable (slope e S) volume 0 u :=
  (continuousOn_slope hS zero_mem_belt hu (by rwa [cos_zero]) hSu).intervalIntegrable

/-- The change of the action is the value of its rate at some latitude in between. -/
lemma exists_slope (hS : 0 ≤ S) (hS1 : S ≤ 1) {u v : ℝ} (hu : u ∈ Icc (-(π / 2)) (π / 2))
    (hv : v ∈ Icc (-(π / 2)) (π / 2)) (hSu : S ≤ cos u) (hSv : S ≤ cos v) :
    ∃ t ∈ uIcc u v, |action e S v - action e S u| = slope e S t * |v - u| := by
  have h1 := intervalIntegrable_slope (e := e) hS hS1 hu hSu
  have h2 := intervalIntegrable_slope (e := e) hS hS1 hv hSv
  have h3 : action e S v - action e S u = ∫ t in u..v, slope e S t := by
    unfold action; rw [intervalIntegral.integral_interval_sub_left h2 h1]
  have h4 := continuousOn_slope (e := e) hS hu hv hSu hSv
  rcases eq_or_ne u v with h | h
  · subst h
    exact ⟨u, left_mem_uIcc, by simp⟩
  obtain ⟨t, ht, h5⟩ := exists_eq_interval_average h h4
  refine ⟨t, uIoo_subset_uIcc_self ht, ?_⟩
  have h6 : v - u ≠ 0 := sub_ne_zero.2 h.symm
  rw [interval_average_eq_div, eq_div_iff h6] at h5
  rw [h3, ← h5, abs_mul, abs_of_nonneg (slope_nonneg t)]

end action

/-! ### Neighboring points -/

lemma sq_le_chord {v : ℝ} (h0 : 0 ≤ v) (h1 : v ≤ 1) : v ^ 2 ≤ (1 + v ^ 2) * (4 * sin (v / 2) ^ 2) := by
  rcases h0.eq_or_lt with h | h
  · subst h; simp
  have h2 := sin_gt_sub_cube (x := v / 2) (by linarith)
  have h3 : 0 ≤ v / 2 - (v / 2) ^ 3 / 6 := by nlinarith [pow_le_one₀ (n := 2) h0 h1]
  have h4 := pow_le_pow_left₀ h3 h2.le 2
  have h5 : v ^ 2 ≤ 1 := pow_le_one₀ h0 h1
  have h6 : (1 : ℝ) ≤ (1 + v ^ 2) * (1 - v ^ 2 / 24) ^ 2 := by nlinarith [sq_nonneg v, sq_nonneg (v ^ 2)]
  calc v ^ 2 ≤ v ^ 2 * ((1 + v ^ 2) * (1 - v ^ 2 / 24) ^ 2) := le_mul_of_one_le_right (sq_nonneg v) h6
    _ = (1 + v ^ 2) * (4 * (v / 2 - (v / 2) ^ 3 / 6) ^ 2) := by ring
    _ ≤ _ := by gcongr

lemma root_nonneg {e : ℝ} (he : e < 1) (t : ℝ) : 0 ≤ 1 - e * cos t ^ 2 := by
  nlinarith [sq_nonneg (cos t), cos_sq_le_one t]

/-- Cauchy's inequality for the two parts of the lower bound. -/
lemma slope_cauchy {e S t φ δ : ℝ} (hS : 0 ≤ S) (hSt : S ≤ cos t) (he : e < 1) :
    (S * φ + slope e S t * δ) ^ 2 ≤ (if S = 0 then 0 else cos t ^ 2 * φ ^ 2) +
      (1 - e * cos t ^ 2) * δ ^ 2 := by
  have hw2 : √(1 - e * cos t ^ 2) ^ 2 = 1 - e * cos t ^ 2 := sq_sqrt (root_nonneg he t)
  unfold slope
  rcases hS.eq_or_lt with h | h
  · subst h
    rw [if_pos rfl, show (0 : ℝ) ^ 2 / cos t ^ 2 = 0 by simp, sub_zero, sqrt_one, mul_one,
      zero_mul, zero_add, zero_add, mul_pow, hw2]
  · rw [if_neg h.ne']
    have hD : 0 < cos t := h.trans_le hSt
    have hG : √(1 - S ^ 2 / cos t ^ 2) ^ 2 = 1 - S ^ 2 / cos t ^ 2 := by
      refine sq_sqrt (sub_nonneg.2 ((div_le_one (by positivity)).2 ?_))
      exact pow_le_pow_left₀ hS hSt 2
    generalize √(1 - S ^ 2 / cos t ^ 2) = G at *
    generalize √(1 - e * cos t ^ 2) = w at *
    generalize cos t = c at *
    rw [← hw2]
    have hS2 : S ^ 2 = c ^ 2 * (1 - G ^ 2) := by rw [hG]; field_simp; ring
    have h5 : 0 ≤ (c * G * φ - w * S * δ / c) ^ 2 := sq_nonneg _
    have h6 : (c * G * φ - w * S * δ / c) ^ 2 =
        c ^ 2 * φ ^ 2 + w ^ 2 * δ ^ 2 - (S * φ + w * G * δ) ^ 2 := by
      field_simp
      linear_combination (c ^ 2 * φ ^ 2 + w ^ 2 * δ ^ 2) * hS2
    linarith

set_option maxHeartbeats 1000000 in
/-- For neighboring points the lower bound holds up to a factor close to `1`. -/
theorem local_estimate {f S η : ℝ} (hf : f < 1) (hS : 0 ≤ S) (hS1 : S ≤ 1) (hη : 0 < η) :
    ∃ ρ > 0, ∀ x ∈ ellipsoid f, ∀ y ∈ ellipsoid f, S ≤ cos (lat f x) → S ≤ cos (lat f y) →
      ‖x - y‖ < ρ → S * apart x y + |action (ecc f) S (lat f y) - action (ecc f) S (lat f x)| ≤
        (1 + η) * ‖x - y‖ := by
  have hb : 0 < 1 - f := by linarith
  have heb : 1 - ecc f = (1 - f) ^ 2 := by unfold ecc; ring
  -- The smaller one of both semi-axes
  obtain ⟨μ, hμ⟩ : ∃ μ, μ = min 1 (1 - f) := ⟨_, rfl⟩
  have μ0 : 0 < μ := by rw [hμ]; exact lt_min one_pos hb
  have μ1 : μ ≤ 1 := by rw [hμ]; exact min_le_left _ _
  have μb : μ ≤ 1 - f := by rw [hμ]; exact min_le_right _ _
  have he : ecc f < 1 := by have := pow_pos hb 2; linarith
  set e := ecc f
  have hroot : ∀ t, μ ^ 2 ≤ 1 - e * cos t ^ 2 := fun t => by
    have h1 := cos_sq_le_one t
    have h2 := sq_nonneg (cos t)
    rcases le_total e 0 with h | h
    · nlinarith
    · nlinarith
  obtain ⟨K, hKdef⟩ : ∃ K, K = |e| / μ ^ 2 := ⟨_, rfl⟩
  have hK : 0 ≤ K := by rw [hKdef]; positivity
  have hKe : |e| = K * μ ^ 2 := by rw [hKdef]; field_simp
  -- The choice of the distance
  have hc : ∀ᶠ u in 𝓝 (0 : ℝ), (1 + 2 * u / S) ^ 2 * (1 + (2 * u / S) ^ 2) < (1 + η) ^ 2 ∧
      (1 + K * (2 * u)) * (1 + (2 * u) ^ 2) < (1 + η) ^ 2 ∧ 2 * u < 1 ∧ 2 * u / S < 1 := by
    have hη2 : 1 < (1 + η) ^ 2 := by nlinarith
    have c1 : Continuous fun u : ℝ => (1 + 2 * u / S) ^ 2 * (1 + (2 * u / S) ^ 2) := by fun_prop
    have c2 : Continuous fun u : ℝ => (1 + K * (2 * u)) * (1 + (2 * u) ^ 2) := by fun_prop
    have c3 : Continuous fun u : ℝ => 2 * u := by fun_prop
    have c4 : Continuous fun u : ℝ => 2 * u / S := by fun_prop
    exact ((c1.tendsto 0).eventually (gt_mem_nhds (by simpa using hη2))).and
      (((c2.tendsto 0).eventually (gt_mem_nhds (by simpa using hη2))).and
        (((c3.tendsto 0).eventually (gt_mem_nhds (by simp))).and
          ((c4.tendsto 0).eventually (gt_mem_nhds (by simp)))))
  obtain ⟨ρ, hρ, hc⟩ := Metric.eventually_nhds_iff.1 hc
  refine ⟨μ * ρ, by positivity, fun x hx y hy hSx hSy hu => ?_⟩
  obtain ⟨v, hvdef⟩ : ∃ v, v = ‖x - y‖ := ⟨_, rfl⟩
  have hv0 : 0 ≤ v := by rw [hvdef]; exact norm_nonneg _
  rw [← hvdef] at hu ⊢
  obtain ⟨u, hudef⟩ : ∃ u, u = v / μ := ⟨_, rfl⟩
  have hu0 : 0 ≤ u := by rw [hudef]; positivity
  have huv : v = μ * u := by rw [hudef]; field_simp
  have hvu : v ≤ u := by rw [huv]; nlinarith
  have huρ : u < ρ := by rw [huv] at hu; exact lt_of_mul_lt_mul_left hu μ0.le
  obtain ⟨c1, c2, c3, c4⟩ := hc (y := u) (by rwa [Real.dist_eq, sub_zero, abs_of_nonneg hu0])
  have hchord := chord hf hx hy
  rw [← hvdef] at hchord
  have hβx := lat_mem (f := f) x
  have hβy := lat_mem (f := f) y
  obtain ⟨t, ht, hslope⟩ := exists_slope (e := e) hS hS1 hβx hβy hSx hSy
  have hSt := le_cos_between hβx hβy ht hSx hSy
  rw [hslope]
  have hφ0 := apart_nonneg x y
  have hφπ := apart_le x y
  have hcx := cos_lat_nonneg (f := f) x
  have hcy := cos_lat_nonneg (f := f) y
  generalize lat f x = β at *
  generalize lat f y = γ at *
  generalize apart x y = φ at *
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = |γ - β| := ⟨_, rfl⟩
  rw [← hδ]
  have hδ0 : 0 ≤ δ := by rw [hδ]; exact abs_nonneg _
  have hδπ : δ ≤ π := by
    rw [hδ, abs_le]; constructor <;> linarith [hβx.1, hβx.2, hβy.1, hβy.2]
  have hsin : sin ((β - γ) / 2) ^ 2 = sin (δ / 2) ^ 2 := by
    rw [hδ]
    rcases abs_cases (γ - β) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
    · rw [show (γ - β) / 2 = -((β - γ) / 2) by ring, sin_neg]; ring
    · congr 2; ring
  rw [hsin] at hchord
  have hW : μ ^ 2 ≤ 1 - e * cos ((β + γ) / 2) ^ 2 := hroot _
  have hW0 : 0 < 1 - e * cos ((β + γ) / 2) ^ 2 := (by positivity : 0 < μ ^ 2).trans_le hW
  have hpi := pi_le_four
  have hsδ : 0 ≤ sin (δ / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [pi_pos])
  have hsφ : 0 ≤ sin (φ / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [pi_pos])
  have hcc : 0 ≤ cos β * cos γ := mul_nonneg hcx hcy
  -- Both differences are small
  have hδu : δ ≤ 2 * u := by
    have h1 : 2 * sin (δ / 2) ≤ u := by
      refine le_of_mul_le_mul_left ?_ μ0
      rw [← huv]
      refine le_of_sq_le_sq ?_ hv0
      linarith [mul_le_mul_of_nonneg_left hW (sq_nonneg (sin (δ / 2))),
        mul_nonneg hcc (sq_nonneg (sin (φ / 2)))]
    have h2 := mul_le_sin (x := δ / 2) (by linarith) (by linarith)
    have h3 : 2 / π * (δ / 2) = δ / π := by ring
    rw [h3, div_le_iff₀ pi_pos] at h2
    linarith [mul_le_mul_of_nonneg_left hpi hsδ]
  have hφu : 0 < S → φ ≤ 2 * u / S := fun hS0 => by
    have h1 : 2 * (S * sin (φ / 2)) ≤ u := by
      refine le_trans (le_of_sq_le_sq ?_ hv0) hvu
      have h2 : S * S ≤ cos β * cos γ := mul_le_mul hSx hSy hS hcx
      linarith [mul_nonneg (sq_nonneg (sin (δ / 2))) hW0.le,
        mul_le_mul_of_nonneg_right h2 (sq_nonneg (sin (φ / 2)))]
    have h2 := mul_le_sin (x := φ / 2) (by linarith) (by linarith)
    have h3 : 2 / π * (φ / 2) = φ / π := by ring
    rw [h3, div_le_iff₀ pi_pos] at h2
    rw [le_div_iff₀ hS0]
    linarith [mul_le_mul_of_nonneg_left h2 hS, mul_le_mul_of_nonneg_left hpi (mul_nonneg hS hsφ)]
  -- The cosines in between
  have htβ : |t - β| ≤ δ ∧ |t - γ| ≤ δ ∧ |t - (β + γ) / 2| ≤ δ / 2 := by
    rw [hδ]
    rcases le_total β γ with h | h
    · rw [uIcc_of_le h] at ht
      rw [abs_of_nonneg (by linarith : 0 ≤ γ - β)]
      refine ⟨?_, ?_, ?_⟩ <;> rw [abs_le] <;> constructor <;> linarith [ht.1, ht.2]
    · rw [uIcc_of_ge h] at ht
      rw [abs_of_nonpos (by linarith : γ - β ≤ 0)]
      refine ⟨?_, ?_, ?_⟩ <;> rw [abs_le] <;> constructor <;> linarith [ht.1, ht.2]
  have hct : 0 ≤ cos t := hS.trans hSt
  have g1 : cos t ≤ cos β + δ := by
    linarith [(le_abs_self _).trans ((abs_cos_sub_cos_le t β).trans htβ.1)]
  have g2 : cos t ≤ cos γ + δ := by
    linarith [(le_abs_self _).trans ((abs_cos_sub_cos_le t γ).trans htβ.2.1)]
  have g3 : 1 - e * cos t ^ 2 ≤ (1 - e * cos ((β + γ) / 2) ^ 2) * (1 + K * δ) := by
    have h1 := (abs_cos_sub_cos_le t ((β + γ) / 2)).trans htβ.2.2
    have h2 : |cos t + cos ((β + γ) / 2)| ≤ 2 :=
      (abs_add_le _ _).trans (by linarith [abs_cos_le_one t, abs_cos_le_one ((β + γ) / 2)])
    have h4 : |cos t ^ 2 - cos ((β + γ) / 2) ^ 2| ≤ δ := by
      rw [show cos t ^ 2 - cos ((β + γ) / 2) ^ 2 =
        (cos t - cos ((β + γ) / 2)) * (cos t + cos ((β + γ) / 2)) by ring, abs_mul]
      calc _ ≤ δ / 2 * 2 := mul_le_mul h1 h2 (abs_nonneg _) (by linarith)
        _ = δ := by ring
    have h5 : -(e * (cos t ^ 2 - cos ((β + γ) / 2) ^ 2)) ≤ K * μ ^ 2 * δ := by
      refine (neg_le_abs _).trans ?_
      rw [abs_mul, ← hKe]
      exact mul_le_mul_of_nonneg_left h4 (abs_nonneg _)
    have h6 := mul_le_mul_of_nonneg_right hW (mul_nonneg hK hδ0)
    linarith
  have cauchy := slope_cauchy (e := e) (φ := φ) (δ := δ) hS hSt he
  -- Both terms
  have t1 : (if S = 0 then 0 else cos t ^ 2 * φ ^ 2) ≤
      (1 + η) ^ 2 * (4 * (cos β * cos γ) * sin (φ / 2) ^ 2) := by
    split_ifs with h
    · positivity
    · have hS0 : 0 < S := hS.lt_of_ne (Ne.symm h)
      have hφ1 := hφu hS0
      have k1 : cos β + δ ≤ cos β * (1 + 2 * u / S) := by
        have : δ ≤ cos β * (2 * u / S) := by
          calc δ ≤ S * (2 * u / S) := by field_simp; linarith
            _ ≤ _ := mul_le_mul_of_nonneg_right hSx (by positivity)
        linarith
      have k2 : cos γ + δ ≤ cos γ * (1 + 2 * u / S) := by
        have : δ ≤ cos γ * (2 * u / S) := by
          calc δ ≤ S * (2 * u / S) := by field_simp; linarith
            _ ≤ _ := mul_le_mul_of_nonneg_right hSy (by positivity)
        linarith
      have k3 : cos t ^ 2 ≤ cos β * cos γ * (1 + 2 * u / S) ^ 2 := by
        calc cos t ^ 2 = cos t * cos t := by ring
          _ ≤ (cos β * (1 + 2 * u / S)) * (cos γ * (1 + 2 * u / S)) :=
            mul_le_mul (g1.trans k1) (g2.trans k2) hct (by positivity)
          _ = _ := by ring
      have k4 := sq_le_chord hφ0 (hφ1.trans c4.le)
      have k5 : (1 + φ ^ 2) ≤ 1 + (2 * u / S) ^ 2 := by
        have := pow_le_pow_left₀ hφ0 hφ1 2; linarith
      calc cos t ^ 2 * φ ^ 2 ≤ (cos β * cos γ * (1 + 2 * u / S) ^ 2) *
            ((1 + (2 * u / S) ^ 2) * (4 * sin (φ / 2) ^ 2)) :=
          mul_le_mul k3 (k4.trans (mul_le_mul_of_nonneg_right k5 (by positivity))) (sq_nonneg φ)
            (by positivity)
        _ = ((1 + 2 * u / S) ^ 2 * (1 + (2 * u / S) ^ 2)) *
            (4 * (cos β * cos γ) * sin (φ / 2) ^ 2) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_right c1.le (by positivity)
  have t2 : (1 - e * cos t ^ 2) * δ ^ 2 ≤
      (1 + η) ^ 2 * (4 * sin (δ / 2) ^ 2 * (1 - e * cos ((β + γ) / 2) ^ 2)) := by
    have k4 := sq_le_chord hδ0 (hδu.trans c3.le)
    have k5 : (1 + δ ^ 2) ≤ 1 + (2 * u) ^ 2 := by
      have := pow_le_pow_left₀ hδ0 hδu 2; linarith
    have k6 : 1 + K * δ ≤ 1 + K * (2 * u) := by linarith [mul_le_mul_of_nonneg_left hδu hK]
    calc (1 - e * cos t ^ 2) * δ ^ 2 ≤ ((1 - e * cos ((β + γ) / 2) ^ 2) * (1 + K * (2 * u))) *
          ((1 + (2 * u) ^ 2) * (4 * sin (δ / 2) ^ 2)) :=
        mul_le_mul (g3.trans (mul_le_mul_of_nonneg_left k6 hW0.le))
          (k4.trans (mul_le_mul_of_nonneg_right k5 (by positivity))) (sq_nonneg δ)
          (mul_nonneg hW0.le (by positivity))
      _ = ((1 + K * (2 * u)) * (1 + (2 * u) ^ 2)) *
          (4 * sin (δ / 2) ^ 2 * (1 - e * cos ((β + γ) / 2) ^ 2)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right c2.le (mul_nonneg (by positivity) hW0.le)
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, hchord]
  linarith

end Crossings
