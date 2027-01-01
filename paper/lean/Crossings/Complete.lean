import Crossings.Curve

/-!
# There are no other geodesics

Through every point of the ellipsoid there is a curve `Geodesic.point` in every direction. A geodesic
is determined by a point and a direction, so these curves are all geodesics of the ellipsoid.
-/

open Real Set

namespace Crossings

lemma eq_zero_of_sq_add {a b : ℝ} (h : a ^ 2 + b ^ 2 = 0) : a = 0 ∧ b = 0 := by
  have h1 := sq_nonneg a
  have h2 := sq_nonneg b
  exact ⟨pow_eq_zero_iff two_ne_zero |>.1 (by linarith), pow_eq_zero_iff two_ne_zero |>.1 (by linarith)⟩

/-- A point of the unit circle belongs to an angle. -/
lemma exists_angle {p q : ℝ} (h : p ^ 2 + q ^ 2 = 1) : ∃ θ, cos θ = p ∧ sin θ = q := by
  have h1 : -1 ≤ p := by nlinarith [sq_nonneg q]
  have h2 : p ≤ 1 := by nlinarith [sq_nonneg q]
  rcases le_total 0 q with hq | hq
  · refine ⟨arccos p, cos_arccos h1 h2, ?_⟩
    rw [sin_arccos, show 1 - p ^ 2 = q ^ 2 by linarith, sqrt_sq hq]
  · refine ⟨-arccos p, by rw [cos_neg, cos_arccos h1 h2], ?_⟩
    rw [sin_neg, sin_arccos, show 1 - p ^ 2 = (-q) ^ 2 by linarith, sqrt_sq (by linarith), neg_neg]

/-- Two vectors of the same length differ by a rotation. -/
lemma exists_rotation {a b c d : ℝ} (h : a ^ 2 + b ^ 2 = c ^ 2 + d ^ 2) :
    ∃ θ, a * cos θ - b * sin θ = c ∧ a * sin θ + b * cos θ = d := by
  rcases (add_nonneg (sq_nonneg a) (sq_nonneg b)).eq_or_lt with h0 | h0
  · obtain ⟨ha, hb⟩ := eq_zero_of_sq_add h0.symm
    obtain ⟨hc, hd⟩ := eq_zero_of_sq_add (h.symm.trans h0.symm)
    exact ⟨0, by simp [ha, hb, hc], by simp [ha, hb, hd]⟩
  · have hr := h0.ne'
    obtain ⟨θ, h1, h2⟩ := exists_angle
      (p := (a * c + b * d) / (a ^ 2 + b ^ 2)) (q := (a * d - b * c) / (a ^ 2 + b ^ 2)) (by
        field_simp
        linear_combination (-(a ^ 2 + b ^ 2)) * h)
    refine ⟨θ, ?_, ?_⟩
    · rw [h1, h2]; field_simp; ring
    · rw [h1, h2]; field_simp; ring

set_option maxHeartbeats 800000 in
/-- The part of `Geodesic.exists_of_direction` with a direction to the east. -/
lemma exists_of_east {f : ℝ} (hf : f < 1) {x T : Space} (hx : x ∈ ellipsoid f)
    (hT : T 0 ^ 2 + T 1 ^ 2 + T 2 ^ 2 = 1)
    (hn : x 0 * T 0 + x 1 * T 1 + x 2 / (1 - f) ^ 2 * T 2 = 0) (hE : 0 ≤ x 0 * T 1 - x 1 * T 0) :
    ∃ (g : Geodesic) (σ : ℝ), g.point f σ = x ∧ g.tangent f σ = T := by
  have hb : 0 < 1 - f := by linarith
  have hb' := hb.ne'
  have he := ecc_lt_one hf
  have heb : ecc f = 1 - (1 - f) ^ 2 := by unfold ecc; ring
  simp only [ellipsoid, mem_ofPred_eq] at hx
  set n := x 2 / (1 - f) with hndef
  set ν := T 2 / (1 - f) with hνdef
  set S := x 0 * T 1 - x 1 * T 0 with hSdef
  set D := x 0 ^ 2 + x 1 ^ 2 with hDdef
  have hx2 : x 2 = (1 - f) * n := by rw [hndef]; field_simp
  have hT2 : T 2 = (1 - f) * ν := by rw [hνdef]; field_simp
  have hD0 : 0 ≤ D := by positivity
  have hD1 : D ≤ 1 := by nlinarith [sq_nonneg n]
  clear_value n ν S D
  have hn' : x 0 * T 0 + x 1 * T 1 = -(n * ν) := by
    rw [hx2, hT2] at hn
    field_simp at hn
    linarith
  -- The speed `w`
  have hroot : 0 < 1 - ecc f * D := by
    rcases le_total 0 (ecc f) with h | h <;> nlinarith
  set w := √(1 - ecc f * D) with hwdef
  have hw : 0 < w := sqrt_pos.2 hroot
  have hw2 : w ^ 2 = 1 - ecc f * D := sq_sqrt hroot.le
  -- Clairaut's relation in the given point
  have clairaut : S ^ 2 + (w * ν) ^ 2 = D := by
    have h1 : (x 0 * T 0 + x 1 * T 1) ^ 2 + S ^ 2 = D * (T 0 ^ 2 + T 1 ^ 2) := by
      rw [hSdef, hDdef]; ring
    have h2 : T 0 ^ 2 + T 1 ^ 2 = 1 - (1 - f) ^ 2 * ν ^ 2 := by rw [hT2] at hT; linarith
    rw [hn', h2] at h1
    rw [mul_pow, hw2, heb]
    linear_combination h1 - ν ^ 2 * hx
  have hS1 : S ≤ 1 := by nlinarith [sq_nonneg (w * ν)]
  have hS2 : 0 ≤ 1 - S ^ 2 := by nlinarith
  -- The arc of the point
  obtain ⟨σ, hσ1, hσ2⟩ := exists_rotation (a := √(1 - S ^ 2)) (b := 0) (c := w * ν) (d := n) (by
    rw [sq_sqrt hS2]; linear_combination -clairaut - hx)
  simp only [zero_mul, sub_zero, add_zero] at hσ1 hσ2
  have hcs := sin_sq_add_cos_sq σ
  have hC2 : √(1 - S ^ 2) ^ 2 = 1 - S ^ 2 := sq_sqrt hS2
  -- The remaining angle is chosen such that the point and the tangent have the right longitude
  have build : ∀ θ : ℝ, cos σ * cos θ - S * sin σ * sin θ = x 0 →
      cos σ * sin θ + S * sin σ * cos θ = x 1 →
      (-(sin σ * (1 - ecc f * S ^ 2 / (1 + w))) * cos θ -
        cos σ * (S - ecc f * S / (1 + w)) * sin θ = w * T 0) →
      (-(sin σ * (1 - ecc f * S ^ 2 / (1 + w))) * sin θ +
        cos σ * (S - ecc f * S / (1 + w)) * cos θ = w * T 1) →
      ∃ (g : Geodesic) (σ : ℝ), g.point f σ = x ∧ g.tangent f σ = T := by
    intro θ p0 p1 t0 t1
    let g : Geodesic := ⟨arcsin S, θ + ecc f * S * lag (ecc f) √(1 - S ^ 2) σ,
      arcsin_nonneg.2 hE, arcsin_le_pi_div_two S⟩
    have gS : g.S = S := sin_arcsin (by linarith) hS1
    have gC : g.C = √(1 - S ^ 2) := cos_arcsin S
    have ga : g.angle f σ = θ := by
      unfold Geodesic.angle
      rw [gS, gC]
      change θ + ecc f * S * lag (ecc f) √(1 - S ^ 2) σ - _ = θ
      ring
    have gw : g.speed f σ = w := by
      unfold Geodesic.speed ww dd
      rw [gC, hσ2, hwdef, show 1 - n ^ 2 = D by linarith]
    refine ⟨g, σ, ?_, ?_⟩
    · ext i
      fin_cases i
      · change cos σ * cos (g.angle f σ) - g.S * sin σ * sin (g.angle f σ) = x 0
        rw [ga, gS]; exact p0
      · change cos σ * sin (g.angle f σ) + g.S * sin σ * cos (g.angle f σ) = x 1
        rw [ga, gS]; exact p1
      · change (1 - f) * (g.C * sin σ) = x 2
        rw [gC, hσ2, hx2]
    · ext i
      fin_cases i
      · change (g.speed f σ)⁻¹ * (g.along f σ * cos (g.angle f σ) -
          g.across f σ * sin (g.angle f σ)) = T 0
        unfold Geodesic.along Geodesic.across
        rw [gw, ga, gS, t0]; field_simp
      · change (g.speed f σ)⁻¹ * (g.along f σ * sin (g.angle f σ) +
          g.across f σ * cos (g.angle f σ)) = T 1
        unfold Geodesic.along Geodesic.across
        rw [gw, ga, gS, t1]; field_simp
      · change (g.speed f σ)⁻¹ * ((1 - f) * (g.C * cos σ)) = T 2
        rw [gw, gC, hσ1, hT2]; field_simp
  have h1w : 1 + w ≠ 0 := by positivity
  have hD : D = cos σ ^ 2 + (S * sin σ) ^ 2 := by
    have : n ^ 2 = (1 - S ^ 2) * sin σ ^ 2 := by rw [← hσ2, mul_pow, hC2]
    linear_combination hx - this - hcs
  rcases hD0.eq_or_lt with hD' | hD'
  · -- A pole
    obtain ⟨hx0, hx1⟩ := eq_zero_of_sq_add (hDdef.symm.trans hD'.symm)
    have hS : S = 0 := by rw [hSdef, hx0, hx1]; ring
    have hc : cos σ = 0 := (eq_zero_of_sq_add (hD.symm.trans hD'.symm)).1
    have hw1 : w = 1 := by rw [hwdef, ← hD']; simp
    have hν : ν = 0 := by
      have := (eq_zero_of_sq_add (clairaut.trans hD'.symm)).2
      rwa [hw1, one_mul] at this
    have hs : sin σ ^ 2 = 1 := by rw [hc] at hcs; linarith
    obtain ⟨θ, h1, h2⟩ := exists_rotation (a := -sin σ) (b := 0) (c := T 0) (d := T 1) (by
      rw [hT2, hν] at hT; linear_combination hs - hT)
    refine build θ ?_ ?_ ?_ ?_
    · rw [hc, hS, hx0]; ring
    · rw [hc, hS, hx1]; ring
    · rw [hc, hS, hw1, ← h1]; ring
    · rw [hc, hS, hw1, ← h2]; ring
  · -- Any other point
    obtain ⟨θ, p0, p1⟩ := exists_rotation (a := cos σ) (b := S * sin σ) (c := x 0) (d := x 1)
      (hD.symm.trans hDdef)
    have hθ := sin_sq_add_cos_sq θ
    set al := -(sin σ * (1 - ecc f * S ^ 2 / (1 + w))) with hal
    set ac := cos σ * (S - ecc f * S / (1 + w)) with hac
    have e1 : cos σ * al + S * sin σ * ac = w * (x 0 * T 0 + x 1 * T 1) := by
      have h3 : n * (w * ν) = (1 - S ^ 2) * (sin σ * cos σ) := by
        rw [← hσ1, ← hσ2]; linear_combination (sin σ * cos σ) * hC2
      have h4 : cos σ * al + S * sin σ * ac = -((1 - S ^ 2) * (sin σ * cos σ)) := by
        rw [hal, hac]; ring
      rw [h4, hn', ← h3]; ring
    have e2 : cos σ * ac - S * sin σ * al = w * S := by
      rw [hal, hac]
      have h3 : w ^ 2 = 1 - ecc f * (cos σ ^ 2 + (S * sin σ) ^ 2) := by rw [hw2, hD]
      field_simp
      linear_combination (-S) * h3 + (S * (1 + w)) * hcs
    have f1 : x 0 * (al * cos θ - ac * sin θ) + x 1 * (al * sin θ + ac * cos θ) =
        w * (x 0 * T 0 + x 1 * T 1) := by
      rw [← e1, ← p0, ← p1]; linear_combination (cos σ * al + S * sin σ * ac) * hθ
    have f2 : x 0 * (al * sin θ + ac * cos θ) - x 1 * (al * cos θ - ac * sin θ) = w * S := by
      rw [← e2, ← p0, ← p1]; linear_combination (cos σ * ac - S * sin σ * al) * hθ
    refine build θ p0 p1 ?_ ?_
    · refine mul_left_cancel₀ hD'.ne' ?_
      rw [hDdef]
      rw [hSdef] at f2
      linear_combination (x 0) * f1 - (x 1) * f2
    · refine mul_left_cancel₀ hD'.ne' ?_
      rw [hDdef]
      rw [hSdef] at f2
      linear_combination (x 1) * f1 + (x 0) * f2

/-- **All geodesics.** Through every point `x` of the ellipsoid and in every direction `T` there is a
geodesic of the form `Geodesic.point`. It runs in the direction of `T` or in the opposite one. -/
theorem Geodesic.exists_of_direction {f : ℝ} (hf : f < 1) {x T : Space} (hx : x ∈ ellipsoid f)
    (hT : ‖T‖ = 1) (hn : x 0 * T 0 + x 1 * T 1 + x 2 / (1 - f) ^ 2 * T 2 = 0) :
    ∃ (g : Geodesic) (σ : ℝ), g.point f σ = x ∧ (g.tangent f σ = T ∨ g.tangent f σ = -T) := by
  have hT' : T 0 ^ 2 + T 1 ^ 2 + T 2 ^ 2 = 1 := by
    have h := EuclideanSpace.norm_sq_eq T
    rw [hT, Fin.sum_univ_three] at h
    simp only [Real.norm_eq_abs, sq_abs] at h
    linarith
  rcases le_total 0 (x 0 * T 1 - x 1 * T 0) with h | h
  · obtain ⟨g, σ, h1, h2⟩ := exists_of_east hf hx hT' hn h
    exact ⟨g, σ, h1, Or.inl h2⟩
  · obtain ⟨g, σ, h1, h2⟩ := exists_of_east (T := -T) hf hx (by simpa using hT')
      (by simp only [PiLp.neg_apply]; linear_combination -hn)
      (by simp only [PiLp.neg_apply]; linarith)
    exact ⟨g, σ, h1, Or.inr h2⟩

end Crossings
