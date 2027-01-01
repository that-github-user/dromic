import Crossings.Hinge
import Crossings.LowerBound
import Crossings.Complete

/-!
# The same geodesic from another start

A ray describes a geodesic with the coordinates of its start and with its azimuth there. This file
moves the start along the geodesic, and it shows that the rays are the geodesics of `Geodesic.lean`,
traversed in one of both directions.
-/

open Real Set Filter Topology

namespace Crossings

variable {f β β' l l' α α' τ τ₀ : ℝ}

/-! ### Directions -/

/-- Every unit vector that is perpendicular to the radius belongs to an azimuth. -/
lemma exists_azimuth {x y z : ℝ} (h1 : x ^ 2 + y ^ 2 + z ^ 2 = 1)
    (h2 : cos β * cos l * x + cos β * sin l * y + sin β * z = 0) :
    ∃ α, cos α * cos β = z ∧ -(cos α * sin β) * cos l - sin α * sin l = x ∧
      -(cos α * sin β) * sin l + sin α * cos l = y := by
  have hβ := sin_sq_add_cos_sq β
  have hl := sin_sq_add_cos_sq l
  obtain ⟨u, hu⟩ : ∃ u, u = cos l * x + sin l * y := ⟨_, rfl⟩
  obtain ⟨s, hs⟩ : ∃ s, s = -(sin l * x) + cos l * y := ⟨_, rfl⟩
  obtain ⟨c, hc⟩ : ∃ c, c = -(sin β * u) + cos β * z := ⟨_, rfl⟩
  have e1 : x = cos l * u - sin l * s := by rw [hu, hs]; linear_combination (-x) * hl
  have e2 : y = sin l * u + cos l * s := by rw [hu, hs]; linear_combination (-y) * hl
  have e3 : cos β * u + sin β * z = 0 := by rw [hu]; linear_combination h2
  have e4 : u = -(sin β * c) := by rw [hc]; linear_combination (-u) * hβ + cos β * e3
  have e5 : z = cos β * c := by rw [hc]; linear_combination (-z) * hβ + sin β * e3
  have e6 : c ^ 2 + s ^ 2 = 1 := by
    have h3 : u ^ 2 + s ^ 2 + z ^ 2 = 1 := by
      rw [e1, e2] at h1; linear_combination h1 - (u ^ 2 + s ^ 2) * hl
    rw [e4, e5] at h3
    linear_combination h3 - c ^ 2 * hβ
  obtain ⟨α, h3, h4⟩ := exists_angle e6
  refine ⟨α, ?_, ?_, ?_⟩
  · rw [h3, e5]; ring
  · rw [h3, h4, e1, e4]; ring
  · rw [h3, h4, e2, e4]; ring

/-- The derivative of `fore`. -/
noncomputable def fore' (β α τ : ℝ) : ℝ := -(sin τ * cos β) - cos τ * (cos α * sin β)

/-- The derivative of `side`. -/
noncomputable def side' (α τ : ℝ) : ℝ := cos τ * sin α

lemma rise_add : rise β α (τ₀ + τ) = cos τ * rise β α τ₀ + sin τ * rise' β α τ₀ := by
  unfold rise rise'; rw [cos_add, sin_add]; ring

lemma fore_add : fore β α (τ₀ + τ) = cos τ * fore β α τ₀ + sin τ * fore' β α τ₀ := by
  unfold fore fore'; rw [cos_add, sin_add]; ring

lemma side_add : side α (τ₀ + τ) = cos τ * side α τ₀ + sin τ * side' α τ₀ := by
  unfold side side'; rw [sin_add]; ring

lemma fore'_sq : fore' β α τ ^ 2 + side' α τ ^ 2 + rise' β α τ ^ 2 = 1 := by
  unfold fore' side' rise'
  linear_combination (1 : ℝ) * sin_sq_add_cos_sq τ + (cos τ ^ 2) * sin_sq_add_cos_sq α +
      (sin τ ^ 2 + cos τ ^ 2 * cos α ^ 2) * sin_sq_add_cos_sq β

lemma frame_perp : fore β α τ * fore' β α τ + side α τ * side' α τ + rise β α τ * rise' β α τ = 0 := by
  unfold fore fore' side side' rise rise'
  linear_combination (-(sin τ * cos τ)) * sin_sq_add_cos_sq β + (sin τ * cos τ) * (1 : ℝ) *
    sin_sq_add_cos_sq α + (sin τ * cos τ * cos α ^ 2) * sin_sq_add_cos_sq β

lemma frame_clairaut : fore β α τ * side' α τ - side α τ * fore' β α τ = clairaut β α := by
  unfold fore fore' side side' clairaut
  linear_combination (cos β * sin α) * sin_sq_add_cos_sq τ

/-- The same integral from another start. -/
lemma integral_shift {h : ℝ → ℝ} (hc : Continuous h) (a x : ℝ) :
    ∫ t in (0 : ℝ)..a + x, h t = (∫ t in (0 : ℝ)..a, h t) + ∫ t in (0 : ℝ)..x, h (a + t) := by
  have h1 := intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable 0 a)
    (hc.intervalIntegrable (μ := MeasureTheory.volume) a (a + x))
  have h2 := intervalIntegral.integral_comp_add_left (a := 0) (b := x) h a
  rw [add_zero] at h2
  rw [← h1, h2]

/-- **Another start.** A geodesic from the arc `τ₀` on is a ray from the point there, for all
coordinates of this point. -/
theorem ray_shift (hf : f < 1) (h : ray f β l α τ₀ = ray f β' l' 0 0) :
    ∃ α', clairaut β' α' = clairaut β α ∧ ∀ τ, ray f β l α (τ₀ + τ) = ray f β' l' α' τ ∧
      rise β α (τ₀ + τ) = rise β' α' τ ∧
      reach (ecc f) β α (τ₀ + τ) = reach (ecc f) β α τ₀ + reach (ecc f) β' α' τ := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have c0 := congrFun (congrArg (·.ofLp) h) 0
  have c1 := congrFun (congrArg (·.ofLp) h) 1
  have c2 := congrFun (congrArg (·.ofLp) h) 2
  simp only [ray_zero, ray_one, ray_two] at c0 c1 c2
  replace c2 := mul_left_cancel₀ h1f c2
  have t0 : twist (ecc f) β' 0 0 = 0 := twist_zero
  rw [t0, add_zero] at c0 c1
  have s0 : fore β' 0 0 = cos β' := by simp [fore]
  have s1 : side 0 0 = 0 := by simp [side]
  have s2 : rise β' 0 0 = sin β' := by simp [rise]
  rw [s0, s1, zero_mul, sub_zero] at c0
  rw [s0, s1, zero_mul, add_zero] at c1
  rw [s2] at c2
  -- The direction at the arc `τ₀`
  set A := l + twist (ecc f) β α τ₀ with hA
  have hA1 := sin_sq_add_cos_sq A
  obtain ⟨α', a0, a1, a2⟩ := exists_azimuth (β := β') (l := l')
    (x := fore' β α τ₀ * cos A - side' α τ₀ * sin A)
    (y := fore' β α τ₀ * sin A + side' α τ₀ * cos A) (z := rise' β α τ₀)
    (by linear_combination (fore' β α τ₀ ^ 2 + side' α τ₀ ^ 2) * hA1 + fore'_sq (β := β) (α := α)
          (τ := τ₀))
    (by
      rw [← c0, ← c1, ← c2]
      linear_combination (fore β α τ₀ * fore' β α τ₀ + side α τ₀ * side' α τ₀) * hA1 +
        frame_perp (β := β) (α := α) (τ := τ₀))
  have hK : clairaut β' α' = clairaut β α := by
    have hl := sin_sq_add_cos_sq l'
    have e1 : clairaut β' α' = cos β' * cos l' * (-(cos α' * sin β') * sin l' + sin α' * cos l') -
        cos β' * sin l' * (-(cos α' * sin β') * cos l' - sin α' * sin l') := by
      unfold clairaut; linear_combination (-(cos β' * sin α')) * hl
    rw [e1, a1, a2, ← c0, ← c1, ← frame_clairaut (τ := τ₀)]
    linear_combination (fore β α τ₀ * side' α τ₀ - side α τ₀ * fore' β α τ₀) * hA1
  have hrise : ∀ τ, rise β α (τ₀ + τ) = rise β' α' τ := fun τ => by
    rw [rise_add, c2, ← a0]; rfl
  have hvel : ∀ τ, vel (ecc f) β α (τ₀ + τ) = vel (ecc f) β' α' τ := fun τ => by
    unfold vel; rw [hrise]
  have htw : ∀ τ, twist (ecc f) β α (τ₀ + τ) = twist (ecc f) β α τ₀ + twist (ecc f) β' α' τ :=
    fun τ => by
      unfold twist
      rw [integral_shift (continuous_twist_rate α), hK]
      simp only [hvel]
      ring
  refine ⟨α', hK, fun τ => ⟨?_, hrise τ, ?_⟩⟩
  · have b0 : fore β' α' τ * cos l' - side α' τ * sin l' =
        cos τ * (cos β' * cos l') + sin τ * (-(cos α' * sin β') * cos l' - sin α' * sin l') := by
      unfold fore side; ring
    have b1 : fore β' α' τ * sin l' + side α' τ * cos l' =
        cos τ * (cos β' * sin l') + sin τ * (-(cos α' * sin β') * sin l' + sin α' * cos l') := by
      unfold fore side; ring
    rw [a1, ← c0] at b0
    rw [a2, ← c1] at b1
    ext i
    fin_cases i
    · change ray f β l α (τ₀ + τ) 0 = ray f β' l' α' τ 0
      rw [ray_zero, ray_zero, htw, ← add_assoc, ← hA, cos_add A, sin_add A, cos_add l', sin_add l',
        fore_add, side_add]
      linear_combination (-cos (twist (ecc f) β' α' τ)) * b0 + sin (twist (ecc f) β' α' τ) * b1
    · change ray f β l α (τ₀ + τ) 1 = ray f β' l' α' τ 1
      rw [ray_one, ray_one, htw, ← add_assoc, ← hA, cos_add A, sin_add A, cos_add l', sin_add l',
        fore_add, side_add]
      linear_combination (-sin (twist (ecc f) β' α' τ)) * b0 - cos (twist (ecc f) β' α' τ) * b1
    · change ray f β l α (τ₀ + τ) 2 = ray f β' l' α' τ 2
      rw [ray_two, ray_two, hrise]
  · unfold reach
    rw [integral_shift (continuous_vel' α)]
    simp only [hvel]

/-- Every point has coordinates. -/
lemma exists_coordinates {x : Space} (hf : f < 1) (hx : x ∈ ellipsoid f) :
    ∃ l, x = ray f (lat f x) l 0 0 := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have h1 := cos_lat_sq hx
  obtain ⟨l, h2, h3⟩ : ∃ l, x 0 = cos (lat f x) * cos l ∧ x 1 = cos (lat f x) * sin l := by
    rcases (cos_lat_nonneg (f := f) x).eq_or_lt with h0 | h0
    · rw [← h0] at h1 ⊢
      have := eq_zero_of_sq_add (a := x 0) (b := x 1) (by linarith)
      exact ⟨0, by simp [this.1], by simp [this.2]⟩
    · obtain ⟨l, h2, h3⟩ := exists_angle (p := x 0 / cos (lat f x)) (q := x 1 / cos (lat f x)) (by
        field_simp; linarith)
      exact ⟨l, by rw [h2]; field_simp, by rw [h3]; field_simp⟩
  refine ⟨l, ?_⟩
  have h4 := sin_lat hx
  ext i
  fin_cases i
  · change x 0 = ray f (lat f x) l 0 0 0
    rw [ray_zero, twist_zero]; simp [fore, side, h2]
  · change x 1 = ray f (lat f x) l 0 0 1
    rw [ray_one, twist_zero]; simp [fore, side, h3]
  · change x 2 = ray f (lat f x) l 0 0 2
    rw [ray_two]; simp only [rise, cos_zero, sin_zero, one_mul, zero_mul, add_zero]
    rw [h4]; field_simp

/-! ### The opposite direction -/

section opposite

variable {e : ℝ}

lemma rise_pi (β α τ : ℝ) : rise β (α + π) τ = rise β α (-τ) := by
  unfold rise; rw [cos_add_pi, cos_neg, sin_neg]; ring

lemma vel_pi (β α τ : ℝ) : vel e β (α + π) τ = vel e β α (-τ) := by unfold vel; rw [rise_pi]

lemma integral_opposite (h : ℝ → ℝ) (x : ℝ) :
    ∫ t in (0 : ℝ)..x, h (-t) = -∫ t in (0 : ℝ)..-x, h t := by
  rw [intervalIntegral.integral_comp_neg, neg_zero, intervalIntegral.integral_symm]

lemma reach_pi (β α τ : ℝ) : reach e β (α + π) τ = -reach e β α (-τ) := by
  unfold reach; simp only [vel_pi]
  exact integral_opposite (vel e β α) τ

lemma twist_pi (β α τ : ℝ) : twist e β (α + π) τ = twist e β α (-τ) := by
  unfold twist clairaut; simp only [vel_pi, sin_add_pi]
  rw [integral_opposite (fun t => 1 / (1 + vel e β α t))]; ring

lemma ray_pi (β l α τ : ℝ) : ray f β l (α + π) τ = ray f β l α (-τ) := by
  unfold ray
  rw [twist_pi, rise_pi, show fore β (α + π) τ = fore β α (-τ) by
      unfold fore; rw [cos_add_pi, cos_neg, sin_neg]; ring,
    show side (α + π) τ = side α (-τ) by unfold side; rw [sin_add_pi, sin_neg]; ring]

end opposite

/-! ### The geodesics of `Geodesic.lean` -/

lemma rise_equator (α τ : ℝ) : rise 0 α τ = cos α * sin τ := by unfold rise; simp; ring

lemma vel_equator (e α τ : ℝ) : vel e 0 α τ = ww e (cos α) τ := by
  unfold vel ww dd; rw [rise_equator]

theorem Geodesic.point_eq_ray (g : Geodesic) (σ : ℝ) : g.point f σ = Crossings.ray f 0 g.node g.azi σ := by
  have h1 : g.angle f σ = g.node + twist (ecc f) 0 g.azi σ := by
    unfold Geodesic.angle twist clairaut lag Geodesic.S Geodesic.C
    simp only [vel_equator, cos_zero]; ring
  ext i
  fin_cases i
  · change g.point f σ 0 = Crossings.ray f 0 g.node g.azi σ 0
    rw [ray_zero, g.point_zero, h1]; simp only [fore, side, Geodesic.S, cos_zero, sin_zero]; ring
  · change g.point f σ 1 = Crossings.ray f 0 g.node g.azi σ 1
    rw [ray_one, g.point_one, h1]; simp only [fore, side, Geodesic.S, cos_zero, sin_zero]; ring
  · change g.point f σ 2 = Crossings.ray f 0 g.node g.azi σ 2
    rw [ray_two, g.point_two, rise_equator]; rfl

theorem Geodesic.length_eq_reach (g : Geodesic) (σ : ℝ) :
    g.length f σ = reach (ecc f) 0 g.azi σ := by
  unfold Geodesic.length len reach; simp only [vel_equator]; rfl

/-- A ray to the east is a part of a geodesic. -/
lemma exists_geodesic_of_east (hf : f < 1) (β l α : ℝ) (hK : 0 ≤ clairaut β α) :
    ∃ (g : Geodesic) (σ₀ : ℝ), g.S = clairaut β α ∧ ∀ τ, ray f β l α τ = g.point f (σ₀ + τ) ∧
      reach (ecc f) β α τ = g.length f (σ₀ + τ) - g.length f σ₀ := by
  have h1 : sin β ^ 2 + (cos α * cos β) ^ 2 = 1 - clairaut β α ^ 2 := by
    unfold clairaut
    linear_combination (cos β ^ 2) * sin_sq_add_cos_sq α + sin_sq_add_cos_sq β
  have h2 : 0 ≤ 1 - clairaut β α ^ 2 := h1 ▸ by positivity
  -- The arc from the equator to the start
  obtain ⟨σ₀, h3, h4⟩ : ∃ σ₀, sin β = √(1 - clairaut β α ^ 2) * sin σ₀ ∧
      cos α * cos β = √(1 - clairaut β α ^ 2) * cos σ₀ := by
    rcases h2.eq_or_lt with h0 | h0
    · rw [← h0] at h1 ⊢
      have := eq_zero_of_sq_add h1
      exact ⟨0, by simp [this.1], by simp [this.2]⟩
    · have hr := sqrt_pos.2 h0
      have hq := sq_sqrt h0.le
      obtain ⟨σ₀, h3, h4⟩ := exists_angle (p := cos α * cos β / √(1 - clairaut β α ^ 2))
        (q := sin β / √(1 - clairaut β α ^ 2)) (by field_simp; rw [hq]; linarith)
      exact ⟨σ₀, by rw [h4]; field_simp, by rw [h3]; field_simp⟩
  set H := √(1 - clairaut β α ^ 2) with hH
  have hH0 : 0 ≤ H := sqrt_nonneg _
  have r1 : ∀ τ, rise β α (-σ₀ + τ) = H * sin τ := fun τ => by
    unfold rise
    rw [h3, h4, show -σ₀ + τ = τ - σ₀ by ring, cos_sub, sin_sub]
    linear_combination (H * sin τ) * sin_sq_add_cos_sq σ₀
  -- The start on the equator
  have hm := ray_mem (β := β) (l := l) hf α (-σ₀)
  have r0 : lat f (ray f β l α (-σ₀)) = 0 := by
    have := r1 0
    rw [add_zero, sin_zero, mul_zero] at this
    unfold lat; rw [ray_two, this]; simp
  obtain ⟨l', hl'⟩ := exists_coordinates hf hm
  rw [r0] at hl'
  obtain ⟨α', hK', hτ⟩ := ray_shift hf hl'
  have k1 : sin α' = clairaut β α := by rw [← hK']; simp [clairaut]
  have k2 : cos α' = H := by
    have := (hτ (π / 2)).2.1
    rw [r1, rise_equator, sin_pi_div_two] at this
    linarith
  have hα0 : 0 ≤ arcsin (sin α') := arcsin_nonneg.2 (by rw [k1]; exact hK)
  have hα1 : arcsin (sin α') ≤ π / 2 := arcsin_le_pi_div_two _
  have k3 : sin (arcsin (sin α')) = sin α' := sin_arcsin (neg_one_le_sin _) (sin_le_one _)
  have k4 : cos (arcsin (sin α')) = cos α' := by
    rw [cos_arcsin, show 1 - sin α' ^ 2 = cos α' ^ 2 by linarith [sin_sq_add_cos_sq α'], sqrt_sq]
    rw [k2]; exact hH0
  let g : Geodesic := ⟨arcsin (sin α'), l', hα0, hα1⟩
  have g1 : ∀ σ, g.point f σ = ray f 0 l' α' σ := fun σ => by
    rw [g.point_eq_ray]; exact ray_congr k4 k3 σ
  have g2 : ∀ σ, g.length f σ = reach (ecc f) 0 α' σ := fun σ => by
    rw [g.length_eq_reach]; exact reach_congr k4 σ
  refine ⟨g, σ₀, by change sin (arcsin (sin α')) = _; rw [k3, k1], fun τ => ⟨?_, ?_⟩⟩
  · rw [g1, ← (hτ _).1]; congr 1; ring
  · have e1 := (hτ (σ₀ + τ)).2.2
    have e2 := (hτ σ₀).2.2
    rw [show -σ₀ + (σ₀ + τ) = τ by ring] at e1
    rw [show -σ₀ + σ₀ = 0 by ring, reach_zero] at e2
    rw [g2, g2]; linarith

/-- Every ray is a part of a geodesic, traversed in one of both directions. -/
theorem exists_geodesic (hf : f < 1) (β l α : ℝ) :
    ∃ (g : Geodesic) (σ₀ s : ℝ), (s = 1 ∨ s = -1) ∧ clairaut β α = s * g.S ∧
      ∀ τ, ray f β l α τ = g.point f (σ₀ + s * τ) ∧
        reach (ecc f) β α τ = s * (g.length f (σ₀ + s * τ) - g.length f σ₀) := by
  rcases le_total 0 (clairaut β α) with h | h
  · obtain ⟨g, σ₀, h1, h2⟩ := exists_geodesic_of_east hf β l α h
    exact ⟨g, σ₀, 1, Or.inl rfl, by rw [h1]; ring, fun τ => by
      rw [one_mul, one_mul]; exact h2 τ⟩
  · have hK : clairaut β (α + π) = -clairaut β α := by unfold clairaut; rw [sin_add_pi]; ring
    obtain ⟨g, σ₀, h1, h2⟩ := exists_geodesic_of_east hf β l (α + π) (by rw [hK]; linarith)
    refine ⟨g, σ₀, -1, Or.inr rfl, by rw [h1, hK]; ring, fun τ => ?_⟩
    obtain ⟨h3, h4⟩ := h2 (-τ)
    rw [ray_pi, neg_neg] at h3
    rw [reach_pi, neg_neg] at h4
    rw [show σ₀ + -1 * τ = σ₀ + -τ by ring]
    exact ⟨h3, by linarith⟩

/-- Every point of a geodesic is the start of a ray in each of both directions. -/
theorem Geodesic.exists_ray (hf : f < 1) (g : Geodesic) (σ₀ : ℝ) {β l : ℝ}
    (h : g.point f σ₀ = Crossings.ray f β l 0 0) {s : ℝ} (hs : s = 1 ∨ s = -1) :
    ∃ α, clairaut β α = s * g.S ∧ ∀ τ, g.point f (σ₀ + s * τ) = Crossings.ray f β l α τ ∧
      s * (g.length f (σ₀ + s * τ) - g.length f σ₀) = reach (ecc f) β α τ := by
  rw [g.point_eq_ray] at h
  obtain ⟨α, hK, hτ⟩ := ray_shift hf h
  have hK' : clairaut β α = g.S := by rw [hK]; simp [clairaut, Geodesic.S]
  rcases hs with rfl | rfl
  · refine ⟨α, by rw [hK']; ring, fun τ => ?_⟩
    rw [one_mul, one_mul, g.point_eq_ray, g.length_eq_reach, g.length_eq_reach]
    exact ⟨(hτ τ).1, by rw [(hτ τ).2.2]; ring⟩
  · refine ⟨α + π, ?_, fun τ => ?_⟩
    · have : clairaut β (α + π) = -clairaut β α := by unfold clairaut; rw [sin_add_pi]; ring
      rw [this, hK']; ring
    · rw [show σ₀ + -1 * τ = σ₀ + -τ by ring, g.point_eq_ray, g.length_eq_reach, g.length_eq_reach,
        ray_pi, reach_pi]
      exact ⟨(hτ (-τ)).1, by rw [(hτ (-τ)).2.2]; ring⟩

end Crossings
