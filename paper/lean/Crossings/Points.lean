import Crossings.Distance

/-!
# Crossings as common points in space

A crossing consists of one arc on each geodesic that lead to the same point. This file translates
the equation of two points into latitudes and longitudes, and it numbers all crossings.
-/

open Real Set

namespace Crossings

/-! ### Polar coordinates in the plane of the equator -/

section polar

variable {e S C : ℝ}

lemma dd_shift (n : ℤ) (x : ℝ) : dd C (n * π + x) = dd C x := by
  have h : sin (n * π + x) ^ 2 = sin x ^ 2 := by
    rw [add_comm, sin_add_int_mul_pi, mul_pow, ← zpow_natCast, ← zpow_mul, mul_comm n, zpow_mul]
    simp
  unfold dd; rw [mul_pow, mul_pow, h]

/-- The point at the arc `n π + x` with `|x| < π / 2` has the longitude `n P + λ(x)`. This holds for
all geodesics but the equator, and it includes the meridians. -/
lemma polar (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (he : e < 1) (ν : ℝ) (n : ℤ) {x : ℝ}
    (hx : x ∈ Ioo (-(π / 2)) (π / 2)) :
    cos (n * π + x) * cos (ν - e * S * lag e C (n * π + x)) -
        S * sin (n * π + x) * sin (ν - e * S * lag e C (n * π + x)) =
      √(dd C x) * cos (ν + n * turn e S C + lon e S C x) ∧
    cos (n * π + x) * sin (ν - e * S * lag e C (n * π + x)) +
        S * sin (n * π + x) * cos (ν - e * S * lag e C (n * π + x)) =
      √(dd C x) * sin (ν + n * turn e S C + lon e S C x) := by
  rcases hS.eq_or_lt with h0 | h0
  · -- A meridian
    subst h0
    have hc := cos_pos_of_mem_Ioo hx
    have hd : √(dd C x) = cos x := by
      rw [dd_eq' h, show cos x ^ 2 + (0 * sin x) ^ 2 = cos x ^ 2 by ring, sqrt_sq hc.le]
    have hl : lon e 0 C x = 0 := by simp [lon]
    have ht : turn e 0 C = π := by simp [turn]
    rw [hd, hl, ht, add_zero, add_comm (n * π) x, cos_add_int_mul_pi, cos_add_int_mul_pi,
      sin_add_int_mul_pi ν]
    constructor <;> simp <;> ring
  · -- Any other geodesic
    obtain ⟨hc, hs⟩ := sphere_polar h h0 (n * π + x)
    have h1 : ν + n * turn e S C + lon e S C x =
        sphereLon S C (n * π + x) + (ν - e * S * lag e C (n * π + x)) := by
      have h2 := lon_eq h h0 he (n * π + x)
      rw [lon_shift h hS, ← turn_eq h h0 he] at h2
      linarith
    rw [h1, cos_add (sphereLon S C _), sin_add (sphereLon S C _), ← dd_shift n x, hc, hs]
    constructor <;> ring

/-- The same description for a geodesic that is not a meridian, for all arcs. -/
lemma polar' (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (he : e < 1) (ν x : ℝ) :
    cos x * cos (ν - e * S * lag e C x) - S * sin x * sin (ν - e * S * lag e C x) =
      √(dd C x) * cos (ν + lon e S C x) ∧
    cos x * sin (ν - e * S * lag e C x) + S * sin x * cos (ν - e * S * lag e C x) =
      √(dd C x) * sin (ν + lon e S C x) := by
  obtain ⟨hc, hs⟩ := sphere_polar h hS x
  have h1 : ν + lon e S C x = sphereLon S C x + (ν - e * S * lag e C x) := by
    rw [lon_eq h hS he]; ring
  rw [h1, cos_add (sphereLon S C _), sin_add (sphereLon S C _), hc, hs]
  constructor <;> ring

/-- Two angles with the same cosine and the same sine differ by whole revolutions. -/
lemma angles_eq {r x y : ℝ} (hr : 0 < r) (hc : r * cos x = r * cos y) (hs : r * sin x = r * sin y) :
    ∃ k : ℤ, x = y + 2 * π * k := by
  have h1 := mul_left_cancel₀ hr.ne' hc
  have h2 := mul_left_cancel₀ hr.ne' hs
  have h3 : cos (x - y) = 1 := by rw [cos_sub, h1, h2]; nlinarith [sin_sq_add_cos_sq y]
  obtain ⟨k, hk⟩ := (cos_eq_one_iff _).1 h3
  exact ⟨k, by linarith⟩

end polar

/-! ### Two geodesics of different steepness -/

/-- The numbers `n` and `k` of a crossing, and the arc `t` that belongs to it. -/
structure Numbers (e S₁ C₁ S₂ C₂ δ σ₁ σ₂ : ℝ) (n k : ℤ) (t : ℝ) : Prop where
  arc₁ : σ₁ = n * π + rho C₁ C₂ t
  arc₂ : σ₂ = t - n * π
  apart : gap e S₁ C₁ S₂ C₂ t = 2 * π * k + n * (turn e S₁ C₁ + turn e S₂ C₂) - δ

namespace Pair

variable {e S₁ C₁ S₂ C₂ : ℝ} (p : Pair e S₁ C₁ S₂ C₂)
include p

/-- Two arcs with the same latitude. -/
lemma exists_arc {σ₁ σ₂ : ℝ} (h : C₁ * sin σ₁ = C₂ * sin σ₂) :
    ∃ n : ℤ, ∃ t : ℝ, σ₁ = n * π + rho C₁ C₂ t ∧ σ₂ = t - n * π := by
  refine ⟨round (σ₁ / π), σ₂ + round (σ₁ / π) * π, ?_, by ring⟩
  set n := round (σ₁ / π)
  have h1 : |σ₁ - n * π| ≤ π / 2 := by
    have h2 := abs_sub_round (σ₁ / π)
    have h3 : σ₁ - n * π = (σ₁ / π - n) * π := by field_simp
    rw [h3, abs_mul, abs_of_pos pi_pos]
    nlinarith [pi_pos]
  have h2 : C₂ / C₁ * sin (σ₂ + n * π) = sin (σ₁ - n * π) := by
    rw [sin_add_int_mul_pi, sin_sub_int_mul_pi]
    have : sin σ₁ = C₂ / C₁ * sin σ₂ := by
      rw [div_mul_eq_mul_div, eq_div_iff p.north₁.ne', ← h]; ring
    rw [this]; ring
  unfold rho
  rw [h2, arcsin_sin (abs_le.1 h1).1 (abs_le.1 h1).2]; ring

lemma sqrt_dd_pos (t : ℝ) : 0 < √(dd C₂ t) := sqrt_pos.2 (dd_pos p.circle₂ p.pos₂)

/-- The longitude of geodesic 2 in the numbering of the crossings. -/
lemma lon_back (n : ℤ) (t : ℝ) : lon e S₂ C₂ (t - n * π) = lon e S₂ C₂ t - n * turn e S₂ C₂ := by
  have := lon_shift (e := e) p.circle₂ p.pos₂.le (-n) t
  rw [← turn_eq p.circle₂ p.pos₂ p.small] at this
  push_cast at this
  rw [show t - n * π = -n * π + t by ring, this]; ring

omit p in
lemma dd_back (n : ℤ) (t : ℝ) : dd C₂ (t - n * π) = dd C₂ t := by
  have := dd_shift (C := C₂) (-n) t
  push_cast at this
  rw [show t - n * π = -n * π + t by ring, this]

end Pair

end Crossings
