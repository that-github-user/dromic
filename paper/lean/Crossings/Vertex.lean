import Crossings.Sturm

/-!
# Behind a vertex

A geodesic passes close to a pole. This file compares the distance between neighboring geodesics on both
sides of the vertex. It is the part of the proof in which the inequality `U ≤ V` of the paper cannot be
followed along the geodesic.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The derivative of an auxiliary function -/

/-- The quantities `t`, `g`, `V` and `P` change with the rates that belong to the way behind a vertex. -/
lemma hasDerivAt_passage {t g V P : ℝ → ℝ} {k r ν s : ℝ}
    (ht : HasDerivAt t (r * (g s * (1 + t s ^ 2))) s) (hg : HasDerivAt g (r * (-(k * t s))) s)
    (hV : HasDerivAt V (r * (-(1 / 2) - 2 * V s ^ 2)) s) (hP : HasDerivAt P (r * (2 * k / g s ^ 2)) s)
    (h1 : g s ≠ 0) (h2 : g s - t s * V s ≠ 0) (h3 : g s + ν * t s ≠ 0) :
    HasDerivAt (fun s => V s / (g s * (g s - t s * V s)) - (ν - g s * t s) / (g s * (g s + ν * t s)) + P s)
      (r * (((ν - g s * t s) / (g s + ν * t s)) ^ 2 - (V s / (g s - t s * V s)) ^ 2 +
        (1 - t s * (V s / (g s - t s * V s))) ^ 2 / 2 +
        (2 * k + g s ^ 2 - 1) / g s ^ 2 / 2 * (1 + t s * (V s / (g s - t s * V s))) ^ 2 +
        k * (1 + t s ^ 2) / (g s + ν * t s) ^ 2)) s := by
  have a1 := hV.fun_div (hg.fun_mul (hg.fun_sub (ht.fun_mul hV))) (mul_ne_zero h1 h2)
  have a2 := ((hg.fun_mul ht).const_sub ν).fun_div (hg.fun_mul (hg.fun_add (ht.const_mul ν)))
    (mul_ne_zero h1 h3)
  refine ((a1.fun_sub a2).fun_add hP).congr_deriv ?_
  generalize t s = t at *
  generalize g s = g at *
  generalize V s = V at *
  obtain ⟨A, hA⟩ : ∃ A, A = g - t * V := ⟨_, rfl⟩
  obtain ⟨B, hB⟩ : ∃ B, B = g + ν * t := ⟨_, rfl⟩
  rw [← hA] at h2 ⊢
  rw [← hB] at h3 ⊢
  field_simp
  rw [hA, hB]
  ring

/-- This derivative is not negative where the function is negative. -/
lemma passage_nonneg {t g V P k ν : ℝ} (hg : 0 < g) (ht : 0 ≤ t) (hν : 0 ≤ ν) (hk : 0 ≤ k)
    (hP : 0 ≤ P) (h1 : 1 ≤ 2 * k + g ^ 2) (h2 : 0 < g - t * V) (h3 : -(g * t) ≤ V)
    (hneg : V / (g * (g - t * V)) - (ν - g * t) / (g * (g + ν * t)) + P < 0) :
    0 ≤ ((ν - g * t) / (g + ν * t)) ^ 2 - (V / (g - t * V)) ^ 2 +
        (1 - t * (V / (g - t * V))) ^ 2 / 2 +
        (2 * k + g ^ 2 - 1) / g ^ 2 / 2 * (1 + t * (V / (g - t * V))) ^ 2 +
        k * (1 + t ^ 2) / (g + ν * t) ^ 2 := by
  have h4 : 0 < g + ν * t := by positivity
  have e1 : V / (g * (g - t * V)) = V / (g - t * V) / g := by field_simp
  have e2 : (ν - g * t) / (g * (g + ν * t)) = (ν - g * t) / (g + ν * t) / g := by field_simp
  rw [e1, e2] at hneg
  have h5 : 0 ≤ (2 * k + g ^ 2 - 1) / g ^ 2 / 2 * (1 + t * (V / (g - t * V))) ^ 2 :=
    mul_nonneg (div_nonneg (div_nonneg (by linarith) (by positivity)) (by norm_num)) (sq_nonneg _)
  have h6 : 0 ≤ k * (1 + t ^ 2) / (g + ν * t) ^ 2 := by positivity
  have h7 : V / (g - t * V) < (ν - g * t) / (g + ν * t) := by
    have : V / (g - t * V) / g < (ν - g * t) / (g + ν * t) / g := by linarith
    exact (div_lt_div_iff_of_pos_right hg).1 this
  rcases le_total 0 V with hV | hV
  · have h8 : 0 ≤ V / (g - t * V) := div_nonneg hV h2.le
    generalize V / (g - t * V) = R at *
    generalize (ν - g * t) / (g + ν * t) = R₀ at *
    nlinarith [sq_nonneg (1 - t * R)]
  · have h8 : V / (g - t * V) ≤ 0 := div_nonpos_of_nonpos_of_nonneg hV h2.le
    have h9 : -t ≤ V / (g - t * V) := by
      rw [le_div_iff₀ h2]
      nlinarith [mul_nonneg ht ht]
    generalize V / (g - t * V) = R at *
    generalize (ν - g * t) / (g + ν * t) = R₀ at *
    nlinarith [sq_nonneg R₀, mul_nonneg ht (neg_nonneg.2 h8), mul_nonneg (neg_nonneg.2 h8)
      (by linarith : 0 ≤ R + t), sq_nonneg (t * R)]

/-! ### Four functions of the arc -/

section functions

variable {e β α τ : ℝ}

/-- The rate at which the longitude changes with the arc. -/
noncomputable def pace (e β α τ : ℝ) : ℝ := clairaut β α * vel e β α τ / rad β α τ

/-- The tangent of the angle at which the geodesic descends. -/
noncomputable def fall (β α τ : ℝ) : ℝ := -rise' β α τ / clairaut β α

/-- The rate at which the geodesic turns to the south. -/
noncomputable def incl (e β α τ : ℝ) : ℝ := rise β α τ / vel e β α τ

/-- The curvature of the ellipsoid, multiplied by the square of the distance from the axis. -/
noncomputable def gath (e β α τ : ℝ) : ℝ := (1 - e) * rad β α τ / vel e β α τ ^ 4

/-- The quotient of `b ^ 2 D` and `2 (1 - D)`. -/
noncomputable def excess (e β α τ : ℝ) : ℝ := (1 - e) * rad β α τ / (2 * rise β α τ ^ 2)

lemma pace_pos (he : e < 1) (hS : 0 < clairaut β α) : 0 < pace e β α τ := swing_rate_pos he hS

lemma rad_eq_fall (hS : 0 < clairaut β α) :
    rad β α τ = clairaut β α ^ 2 * (1 + fall β α τ ^ 2) := by
  unfold fall; rw [rad_eq]; field_simp

lemma gath_nonneg (he : e < 1) (hS : 0 < clairaut β α) : 0 ≤ gath e β α τ := by
  have := vel_pos (β := β) (α := α) (τ := τ) he
  have := rad_pos (τ := τ) hS
  have : 0 < 1 - e := by linarith
  unfold gath; positivity

lemma hasDerivAt_fall (he : e < 1) (hS : 0 < clairaut β α) (τ : ℝ) : HasDerivAt (fall β α)
    (pace e β α τ * (incl e β α τ * (1 + fall β α τ ^ 2))) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  refine ((hasDerivAt_rise'_arc τ).fun_neg.div_const (clairaut β α)).congr_deriv ?_
  have h1 := rad_eq_fall (τ := τ) hS
  unfold pace incl
  generalize fall β α τ = t at *
  field_simp
  linear_combination (rise β α τ) * h1

lemma hasDerivAt_incl (he : e < 1) (hS : 0 < clairaut β α) (τ : ℝ) : HasDerivAt (incl e β α)
    (pace e β α τ * (-(gath e β α τ * fall β α τ))) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  refine ((isJacobi_rise' (β := β) (α := α) he).deriv' τ).congr_deriv ?_
  unfold pace gath fall
  field_simp

lemma hasDerivAt_excess (he : e < 1) (hS : 0 < clairaut β α) (h : rise β α τ ≠ 0) :
    HasDerivAt (excess e β α) (pace e β α τ * (2 * incl e β α τ * fall β α τ * excess e β α τ /
      rise β α τ ^ 2)) τ := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  refine (((hasDerivAt_rad (β := β) (hasDerivAt_const τ α) (hasDerivAt_id' τ)).const_mul (1 - e)).fun_div
    (((hasDerivAt_rise_arc τ).fun_pow 2).const_mul 2) (by positivity)).congr_deriv ?_
  unfold pace incl fall excess
  have h1 : rad β α τ = 1 - rise β α τ ^ 2 := rfl
  field_simp
  rw [h1]
  push_cast
  ring

/-- `g ^ 2 (1 + 2 m) = 1`. -/
lemma incl_sq (he : e < 1) (h : rise β α τ ≠ 0) :
    incl e β α τ ^ 2 * (1 + 2 * excess e β α τ) = 1 := by
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he
  have h1 : rad β α τ = 1 - rise β α τ ^ 2 := rfl
  unfold incl excess
  field_simp
  linear_combination h1 - hq

/-- A function with a derivative that is not negative grows. -/
lemma le_of_hasDerivAt_on {F F' : ℝ → ℝ} {u v : ℝ} (huv : u ≤ v)
    (h : ∀ x ∈ Icc u v, HasDerivAt F (F' x) x) (h0 : ∀ x ∈ Ioo u v, 0 ≤ F' x) : F u ≤ F v := by
  have hm : MonotoneOn F (Icc u v) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc u v)
      (fun t ht => (h t ht).continuousAt.continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
    · exact (h t (interior_subset ht)).differentiableAt.differentiableWithinAt
    · rw [(h t (interior_subset ht)).deriv]
      rw [interior_Icc] at ht
      exact h0 t ht
  exact hm (left_mem_Icc.2 huv) (right_mem_Icc.2 huv) huv

end functions

/-! ### The way from the vertex to the equator -/

section vertex

variable {e N s : ℝ}

lemma clairaut_vertex : clairaut N (π / 2) = cos N := by unfold clairaut; rw [sin_pi_div_two, mul_one]

lemma rise_vertex : rise N (π / 2) s = sin N * cos s := by
  unfold rise; rw [cos_pi_div_two]; ring

lemma rise'_vertex : rise' N (π / 2) s = -(sin N * sin s) := by
  unfold rise'; rw [cos_pi_div_two]; ring

lemma rad_vertex_mono (hs : 0 ≤ s) {u : ℝ} (hu : 0 ≤ u) (hus : u ≤ s) (h : s ≤ π / 2) :
    rad N (π / 2) u ≤ rad N (π / 2) s := by
  unfold rad
  rw [rise_vertex, rise_vertex, mul_pow, mul_pow]
  have h1 : cos s ≤ cos u := cos_le_cos_of_nonneg_of_le_pi hu (by linarith [pi_pos]) hus
  have h2 : 0 ≤ cos s := cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], h⟩
  have h3 : cos s ^ 2 ≤ cos u ^ 2 := pow_le_pow_left₀ h2 h1 2
  nlinarith [mul_le_mul_of_nonneg_left h3 (sq_nonneg (sin N))]

/-- The first bound for the longitude from the vertex on: `g sin x ≥ t cos x`. -/
lemma fall_cos_le (he : e < 0) (hN : 0 < cos N) (hC : 0 ≤ sin N) (h0 : 0 ≤ s) (h1 : s ≤ π)
    (h : swing e N (π / 2) s ≤ π) : fall N (π / 2) s * cos (swing e N (π / 2) s) ≤
      incl e N (π / 2) s * sin (swing e N (π / 2) s) := by
  have he1 : e < 1 := by linarith
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have mono := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hS
  have hd := (isJacobi_rise' (e := e) (β := N) (α := π / 2) he1).hasDerivAt_wron he1 hS 1 0
  have key := le_of_hasDerivAt_nonneg h0 (fun t => (hd t).fun_neg) fun t ht => by
    have b1 : 0 < swing e N (π / 2) t := by have := mono ht.1; rwa [swing_zero] at this
    have b2 : swing e N (π / 2) t < π := (mono ht.2).trans_le h
    have b3 := sin_pos_of_pos_of_lt_pi b1 b2
    have b4 := stiff_lt_one (τ := t) he hS
    have b5 : 0 ≤ -rise' N (π / 2) t := by
      rw [rise'_vertex, neg_neg]
      exact mul_nonneg hC (sin_nonneg_of_nonneg_of_le_pi ht.1.le (ht.2.le.trans h1))
    rw [neg_nonneg, one_mul, sub_zero, one_pow]
    refine div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (swing_rate_pos he1 hS).le ?_)
      (sqrt_nonneg _)
    exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (by linarith) b5) b3.le
  have z : wron e N (π / 2) (fun τ => -rise' N (π / 2) τ) (fun τ => rise N (π / 2) τ / vel e N (π / 2) τ)
      1 0 0 = 0 := by simp [wron, rise'_vertex]
  rw [z, neg_zero, neg_nonneg] at key
  have hv := vel_pos (β := N) (α := π / 2) (τ := s) he1
  have hr := rad_pos (τ := s) hS
  have hre := rad_eq (β := N) (α := π / 2) (τ := s)
  unfold wron at key
  rw [div_nonpos_iff] at key
  have key2 : 1 * -rise' N (π / 2) s * cos (1 * (swing e N (π / 2) s - 0)) -
      (rad N (π / 2) s * (rise N (π / 2) s / vel e N (π / 2) s) + rise N (π / 2) s * rise' N (π / 2) s *
        -rise' N (π / 2) s / vel e N (π / 2) s) / clairaut N (π / 2) *
          sin (1 * (swing e N (π / 2) s - 0)) ≤ 0 := by
    rcases key with ⟨_, k2⟩ | ⟨k1, _⟩
    · exact absurd k2 (not_le.2 (sqrt_pos.2 hr))
    · exact k1
  rw [one_mul, one_mul, sub_zero, hre] at key2
  unfold fall incl
  have e1 : ((clairaut N (π / 2) ^ 2 + rise' N (π / 2) s ^ 2) * (rise N (π / 2) s / vel e N (π / 2) s) +
      rise N (π / 2) s * rise' N (π / 2) s * -rise' N (π / 2) s / vel e N (π / 2) s) / clairaut N (π / 2) =
      clairaut N (π / 2) * (rise N (π / 2) s / vel e N (π / 2) s) := by field_simp; ring
  rw [e1] at key2
  rw [div_mul_eq_mul_div, div_le_iff₀ hS]
  linarith

/-- The second bound for the longitude from the vertex on: `(1 - m) tan x ≤ t`. -/
lemma swing_le_arctan (he : e ≤ 0) (hN : 0 < cos N) (hC : 0 < sin N) (h0 : 0 ≤ s) (h1 : s < π / 2)
    (h : excess e N (π / 2) s < 1) :
    swing e N (π / 2) s ≤ arctan (fall N (π / 2) s / (1 - excess e N (π / 2) s)) := by
  have he1 : e < 1 := by linarith
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have hz : ∀ u ∈ Icc 0 s, 0 < rise N (π / 2) u := fun u hu => by
    rw [rise_vertex]
    exact mul_pos hC (cos_pos_of_mem_Ioo ⟨by linarith [hu.1, pi_pos], by linarith [hu.2]⟩)
  have hm : ∀ u ∈ Icc 0 s, excess e N (π / 2) u < 1 := fun u hu => by
    refine lt_of_le_of_lt ?_ h
    have a1 := rad_vertex_mono (N := N) h0 hu.1 hu.2 h1.le
    have a2 : rise N (π / 2) s ^ 2 ≤ rise N (π / 2) u ^ 2 := by unfold rad at a1; linarith
    have a3 := hz u hu
    have a4 := hz s (right_mem_Icc.2 h0)
    have a5 := rad_pos (τ := s) hS
    have a6 : 0 < 1 - e := by linarith
    unfold excess
    gcongr
  have key := le_of_hasDerivAt_on (F := fun u => arctan (fall N (π / 2) u / (1 - excess e N (π / 2) u)) -
      swing e N (π / 2) u) h0 (fun u hu => ((((hasDerivAt_fall he1 hS u).fun_div
        ((hasDerivAt_excess he1 hS (hz u hu).ne').const_sub 1) (by linarith [hm u hu])).arctan).fun_sub
          (hasDerivAt_swing_arc hS u))) fun u hu => ?_
  · have z1 : fall N (π / 2) 0 = 0 := by unfold fall; rw [rise'_vertex]; simp
    simp only [z1, zero_div, arctan_zero, swing_zero, sub_zero] at key
    linarith
  · have hu' : u ∈ Icc 0 s := ⟨hu.1.le, hu.2.le⟩
    have a1 := hm u hu'
    have a2 := hz u hu'
    have a3 := incl_sq (e := e) (β := N) (α := π / 2) he1 a2.ne'
    have a4 := pace_pos (e := e) (β := N) (α := π / 2) (τ := u) he1 hS
    have hv := vel_pos (β := N) (α := π / 2) (τ := u) he1
    have a5 : 0 < incl e N (π / 2) u := div_pos a2 hv
    have a6 : 0 ≤ excess e N (π / 2) u := by
      have := rad_pos (τ := u) hS
      have : 0 < 1 - e := by linarith
      unfold excess; positivity
    have a7 : rise N (π / 2) u ^ 2 ≤ 1 := rise_sq_le
    change 0 ≤ _ - pace e N (π / 2) u
    have a8 : 0 < 1 - excess e N (π / 2) u := by linarith
    generalize pace e N (π / 2) u = r at *
    generalize incl e N (π / 2) u = g at *
    generalize fall N (π / 2) u = t at *
    generalize excess e N (π / 2) u = m at *
    generalize rise N (π / 2) u = z at *
    -- two inequalities between `g` and `m`
    have b1 : 1 - m ≤ g := by
      by_contra hcon
      push Not at hcon
      have : g ^ 2 < (1 - m) ^ 2 := pow_lt_pow_left₀ hcon a5.le two_ne_zero
      nlinarith [mul_nonneg a6 a6, mul_nonneg (mul_nonneg a6 a6) a8.le]
    have b2 : 1 ≤ g * (1 + m) := by
      by_contra hcon
      push Not at hcon
      have : (g * (1 + m)) ^ 2 < 1 := by
        have := pow_lt_pow_left₀ hcon (by positivity) two_ne_zero
        simpa using this
      nlinarith [mul_nonneg (sq_nonneg g) (sq_nonneg m)]
    have b3 : (1 - m) ^ 2 + t ^ 2 ≤ g * (1 + t ^ 2) * (1 - m) + t * (2 * g * t * m / z ^ 2) := by
      have c1 : 2 * g * t * m ≤ 2 * g * t * m / z ^ 2 ∨ t < 0 := by
        rcases le_or_gt 0 t with ht | ht
        · left
          rw [le_div_iff₀ (by positivity)]
          exact mul_le_of_le_one_right (by positivity) a7
        · exact Or.inr ht
      have c2 : 2 * g * t ^ 2 * m ≤ t * (2 * g * t * m / z ^ 2) := by
        have : t * (2 * g * t * m / z ^ 2) = 2 * g * t ^ 2 * m / z ^ 2 := by ring
        rw [this, le_div_iff₀ (by positivity)]
        exact mul_le_of_le_one_right (by positivity) a7
      nlinarith [mul_nonneg (sub_nonneg.2 b1) a8.le, mul_nonneg (sub_nonneg.2 b2) (sq_nonneg t)]
    have b4 : 1 / (1 + (t / (1 - m)) ^ 2) * ((r * (g * (1 + t ^ 2)) * (1 - m) - t *
        -(r * (2 * g * t * m / z ^ 2))) / (1 - m) ^ 2) - r =
        r * (g * (1 + t ^ 2) * (1 - m) + t * (2 * g * t * m / z ^ 2) - ((1 - m) ^ 2 + t ^ 2)) /
          ((1 - m) ^ 2 + t ^ 2) := by
      generalize 2 * g * t * m / z ^ 2 = y
      have : (1 - m) ^ 2 + t ^ 2 ≠ 0 := by positivity
      have : 1 + (t / (1 - m)) ^ 2 ≠ 0 := by positivity
      field_simp
      ring
    rw [b4]
    exact div_nonneg (mul_nonneg a4.le (by linarith)) (by positivity)

lemma sin_le_of_le_arctan {x y : ℝ} (h0 : 0 ≤ x) (h : x ≤ arctan y) :
    x < π / 2 ∧ sin x ≤ y * cos x := by
  have h1 : x < π / 2 := h.trans_lt (arctan_lt_pi_div_two y)
  refine ⟨h1, ?_⟩
  have hc : 0 < cos x := cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], h1⟩
  have h2 : tan x ≤ y := by
    have := strictMonoOn_tan.monotoneOn (a := x) (b := arctan y) ⟨by linarith [pi_pos], h1⟩
      ⟨neg_pi_div_two_lt_arctan y, arctan_lt_pi_div_two y⟩ h
    rwa [tan_arctan] at this
  rwa [tan_eq_sin_div_cos, div_le_iff₀ hc] at h2

end vertex

/-! ### Caps and belt -/

section cap

variable {e b β α τ : ℝ}

/-- In the belt the curvature is large enough. -/
lemma le_gath (hb : b ^ 2 = 1 - e) (hb1 : 1 ≤ b) (hb2 : b ≤ 2) (hS : 0 < clairaut β α)
    (h : 1 ≤ (b + 1) ^ 2 * rad β α τ) : 1 / 4 ≤ gath e β α τ := by
  have he : e < 1 := by nlinarith
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  have hd1 := rad_le_one (β := β) (α := α) (τ := τ)
  have he' : e = 1 - b ^ 2 := by linarith
  unfold gath
  rw [le_div_iff₀ (by positivity), show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq, ← hb, he']
  generalize rad β α τ = D at *
  have h1 : (b - 1) ^ 2 * D ≤ 1 := by
    have : (b - 1) ^ 2 ≤ 1 := by nlinarith
    calc (b - 1) ^ 2 * D ≤ 1 * D := by gcongr
      _ ≤ 1 := by linarith
  nlinarith [mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 h1)]

variable (hb : b ^ 2 = 1 - e) (hb1 : 1 ≤ b) (hb2 : b ≤ 2) (hS : 0 < clairaut β α)
  (h : (b + 1) ^ 2 * rad β α τ ≤ 1)

include hb hb1 hb2 hS h

lemma rad_cap : rad β α τ ≤ 1 / 4 ∧ b ^ 2 * rad β α τ * 2 ≤ 1 - rad β α τ ∧
    -e * rad β α τ ≤ 1 / 3 := by
  have hd := rad_pos (τ := τ) hS
  have he' : e = 1 - b ^ 2 := by linarith
  rw [he']
  generalize rad β α τ = D at *
  refine ⟨?_, ?_, ?_⟩
  · have : 4 * D ≤ (b + 1) ^ 2 * D := by gcongr; nlinarith
    linarith
  · have : (2 * b ^ 2 + 1) * D ≤ (b + 1) ^ 2 * D := by gcongr; nlinarith
    linarith
  · have : 3 * (b ^ 2 - 1) * D ≤ (b + 1) ^ 2 * D := by gcongr; nlinarith
    linarith

lemma rise_sq_cap : 0 < rise β α τ ^ 2 := by
  have h1 := (rad_cap hb hb1 hb2 hS h).1
  have h2 : rad β α τ = 1 - rise β α τ ^ 2 := rfl
  linarith

lemma excess_le : excess e β α τ ≤ 1 / 4 := by
  have h1 := (rad_cap hb hb1 hb2 hS h).2.1
  have h2 : rad β α τ = 1 - rise β α τ ^ 2 := rfl
  have h3 := rise_sq_cap hb hb1 hb2 hS h
  unfold excess
  rw [div_le_iff₀ (by positivity), ← hb]
  linarith

lemma one_le_gath_add : 1 ≤ 2 * gath e β α τ + incl e β α τ ^ 2 := by
  have he : e < 1 := by nlinarith
  have h1 := (rad_cap hb hb1 hb2 hS h).2.2
  have h2 : rise β α τ ^ 2 = 1 - rad β α τ := by unfold rad; ring
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  have h3 : 2 * gath e β α τ + incl e β α τ ^ 2 - 1 =
      (1 - e) * rad β α τ * (1 + e * rad β α τ) / vel e β α τ ^ 4 := by
    unfold gath incl
    rw [div_pow, h2]
    field_simp
    rw [show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq]
    ring
  have h4 : 0 ≤ (1 - e) * rad β α τ * (1 + e * rad β α τ) / vel e β α τ ^ 4 := by
    have : 0 < 1 - e := by linarith
    have : 0 ≤ 1 + e * rad β α τ := by linarith
    positivity
  linarith

lemma le_gath_add : 1 / 4 ≤ gath e β α τ + (1 - excess e β α τ) ^ 2 / 4 := by
  have he : e < 1 := by nlinarith
  have h1 := rad_cap hb hb1 hb2 hS h
  have h2 : rise β α τ ^ 2 = 1 - rad β α τ := by unfold rad; ring
  have h3 := rise_sq_cap hb hb1 hb2 hS h
  have hv := vel_pos (β := β) (α := α) (τ := τ) he
  have hq := vel_sq' (β := β) (α := α) (τ := τ) he
  have hd := rad_pos (τ := τ) hS
  have h4 : excess e β α τ / 2 ≤ gath e β α τ := by
    unfold excess gath
    rw [div_div, div_le_div_iff₀ (by positivity) (by positivity)]
    have : vel e β α τ ^ 4 ≤ 2 * rise β α τ ^ 2 * 2 := by
      rw [show vel e β α τ ^ 4 = (vel e β α τ ^ 2) ^ 2 by ring, hq, h2]
      have a1 : 0 ≤ 1 - e * rad β α τ := by rw [← hq]; positivity
      nlinarith [h1.1, h1.2.2]
    have h5 : 0 < 1 - e := by linarith
    exact mul_le_mul_of_nonneg_left this (by positivity)
  nlinarith [sq_nonneg (excess e β α τ)]

end cap

/-! ### The way through a cap -/

section passage

variable {e b β α N s θ τN : ℝ}

/-- The integral that describes the curvature on the way. -/
noncomputable def lens (e N s : ℝ) : ℝ := -e * ∫ u in (0 : ℝ)..s, cos u ^ 2 / vel e N (π / 2) u

lemma continuous_lens_rate (he : e < 1) : Continuous fun u => cos u ^ 2 / vel e N (π / 2) u :=
  (continuous_cos.pow 2).div (continuous_vel' _) fun _ => (vel_pos he).ne'

lemma hasDerivAt_lens (he : e < 1) (s : ℝ) :
    HasDerivAt (lens e N) (-e * (cos s ^ 2 / vel e N (π / 2) s)) s :=
  ((hasStrictDerivAt_integral (continuous_lens_rate he) s).hasDerivAt).const_mul (-e)

lemma lens_zero : lens e N 0 = 0 := by simp [lens]

lemma lens_nonneg (he : e ≤ 0) (hs : 0 ≤ s) : 0 ≤ lens e N s := by
  have he1 : e < 1 := by linarith
  have := le_of_hasDerivAt_nonneg hs (hasDerivAt_lens (N := N) he1) fun t _ =>
    mul_nonneg (by linarith) (div_nonneg (sq_nonneg _) (vel_pos he1).le)
  rwa [lens_zero] at this

/-- The integral of `2 K D / g ^ 2` with respect to the longitude. -/
noncomputable def loss (e N s : ℝ) : ℝ :=
  2 * cos N / sin N ^ 2 * (vel e N (π / 2) s * tan s + sin N ^ 2 * lens e N s)

lemma hasDerivAt_loss (he : e < 1) (hN : 0 < cos N) (hC : 0 < sin N) (hs : 0 < cos s) :
    HasDerivAt (loss e N) (pace e N (π / 2) s * (2 * gath e N (π / 2) s / incl e N (π / 2) s ^ 2)) s := by
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have hv := vel_pos (β := N) (α := π / 2) (τ := s) he
  have hq := vel_sq' (β := N) (α := π / 2) (τ := s) he
  have hd := rad_pos (τ := s) hS
  refine ((((hasDerivAt_vel_arc (β := N) (α := π / 2) he s).fun_mul (hasDerivAt_tan hs.ne')).fun_add
    ((hasDerivAt_lens he s).const_mul (sin N ^ 2))).const_mul (2 * cos N / sin N ^ 2)).congr_deriv ?_
  unfold pace gath incl
  have h1 : rad N (π / 2) s = 1 - (sin N * cos s) ^ 2 := by unfold rad; rw [rise_vertex]
  rw [clairaut_vertex, rise_vertex, rise'_vertex, tan_eq_sin_div_cos]
  have h2 := sin_sq_add_cos_sq s
  generalize vel e N (π / 2) s = w at *
  generalize rad N (π / 2) s = D at *
  generalize cos s = c at *
  generalize sin s = k at *
  generalize sin N = C at *
  field_simp
  have h3 : k ^ 2 = 1 - c ^ 2 := by linarith
  linear_combination (-(e * C ^ 2 * c ^ 2)) * h3 + hq - e * h1

/-- Half of the cotangent. -/
noncomputable def hcot (x : ℝ) : ℝ := cos x / (2 * sin x)

/-- The inequalities on the way from the vertex through the cap. -/
lemma cap_bounds (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hN : 0 < cos N) (hC : 0 < sin N)
    (h0 : 0 ≤ s) (h1 : s < π / 2) (hcap : (b + 1) ^ 2 * rad N (π / 2) s ≤ 1) :
    0 < cos s ∧ 0 < incl e N (π / 2) s ∧ 0 ≤ fall N (π / 2) s ∧
      1 ≤ 2 * gath e N (π / 2) s + incl e N (π / 2) s ^ 2 ∧ 0 ≤ swing e N (π / 2) s ∧
      swing e N (π / 2) s < π / 2 ∧
      fall N (π / 2) s * cos (swing e N (π / 2) s) ≤ incl e N (π / 2) s * sin (swing e N (π / 2) s) ∧
      sin (swing e N (π / 2) s) ≤ 2 * incl e N (π / 2) s * fall N (π / 2) s *
        cos (swing e N (π / 2) s) ∧ (1 - excess e N (π / 2) s) * sin (swing e N (π / 2) s) ≤
        fall N (π / 2) s * cos (swing e N (π / 2) s) := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have mono := strictMono_swing (e := e) (β := N) (α := π / 2) he1 hS
  have cu : 0 < cos s := cos_pos_of_mem_Ioo ⟨by linarith, h1⟩
  have hz : 0 < rise N (π / 2) s := by rw [rise_vertex]; exact mul_pos hC cu
  have g0 : 0 < incl e N (π / 2) s := div_pos hz (vel_pos he1)
  have t0 : 0 ≤ fall N (π / 2) s := by
    unfold fall; rw [rise'_vertex, neg_neg]
    exact div_nonneg (mul_nonneg hC.le (sin_nonneg_of_nonneg_of_le_pi h0 (by linarith))) hS.le
  have m1 := excess_le hb hb1.le hb2 hS hcap
  have x0 : 0 ≤ swing e N (π / 2) s := by have := mono.monotone h0; rwa [swing_zero] at this
  obtain ⟨x1, x2⟩ := sin_le_of_le_arctan x0 (swing_le_arctan he.le hN hC h0 h1 (by linarith))
  have cx : 0 < cos (swing e N (π / 2) s) := cos_pos_of_mem_Ioo ⟨by linarith, x1⟩
  have x3 := fall_cos_le he hN hC.le h0 (by linarith) (by linarith : swing e N (π / 2) s ≤ π)
  have gm := incl_sq (e := e) he1 hz.ne'
  have m2 : 0 < 1 - excess e N (π / 2) s := by linarith
  have x5 : (1 - excess e N (π / 2) s) * sin (swing e N (π / 2) s) ≤
      fall N (π / 2) s * cos (swing e N (π / 2) s) := by
    have := mul_le_mul_of_nonneg_left x2 m2.le
    refine this.trans (le_of_eq ?_)
    field_simp
  refine ⟨cu, g0, t0, one_le_gath_add hb hb1.le hb2 hS hcap, x0, x1, x3, ?_, x5⟩
  refine x2.trans (mul_le_mul_of_nonneg_right ?_ cx.le)
  rw [div_le_iff₀ m2]
  generalize incl e N (π / 2) s = g at *
  generalize excess e N (π / 2) s = m at *
  have h2 : 1 ≤ 2 * g * (1 - m) := by
    have g1 : 2 / 3 ≤ g ^ 2 := by nlinarith [sq_nonneg g]
    by_contra hcon
    push Not at hcon
    have : (2 * g * (1 - m)) ^ 2 < 1 := by
      have := pow_lt_pow_left₀ hcon (by positivity) two_ne_zero
      simpa using this
    nlinarith [mul_nonneg (by linarith : 0 ≤ 1 / 4 - m) m2.le]
  nlinarith

/-- The same inequalities, if the longitude counts from a point before the vertex. -/
lemma cap_bounds' (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hN : 0 < cos N) (hC : 0 < sin N)
    (h0 : 0 ≤ s) (h1 : s < π / 2) (hcap : (b + 1) ^ 2 * rad N (π / 2) s ≤ 1) (hθ : 0 < θ)
    (hθ1 : θ ≤ π / 2) : 0 < sin (θ + swing e N (π / 2) s) ∧
      0 < incl e N (π / 2) s - fall N (π / 2) s * hcot (θ + swing e N (π / 2) s) ∧
      -(incl e N (π / 2) s * fall N (π / 2) s) ≤ hcot (θ + swing e N (π / 2) s) := by
  have hpi := pi_pos
  obtain ⟨cu, g0, t0, _, x0, x1, x3, x4, _⟩ := cap_bounds hb hb1 hb2 hN hC h0 h1 hcap
  have sθ : 0 < sin θ := sin_pos_of_pos_of_lt_pi hθ (by linarith)
  have cθ : 0 ≤ cos θ := cos_nonneg_of_mem_Icc ⟨by linarith, hθ1⟩
  have s1 : 0 < sin (θ + swing e N (π / 2) s) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith)
  have cx : 0 < cos (swing e N (π / 2) s) := cos_pos_of_mem_Ioo ⟨by linarith, x1⟩
  have sx : 0 ≤ sin (swing e N (π / 2) s) := sin_nonneg_of_nonneg_of_le_pi x0 (by linarith)
  unfold hcot
  refine ⟨s1, ?_, ?_⟩
  · have k1 : incl e N (π / 2) s - fall N (π / 2) s *
        (cos (θ + swing e N (π / 2) s) / (2 * sin (θ + swing e N (π / 2) s))) =
        (2 * incl e N (π / 2) s * sin (θ + swing e N (π / 2) s) - fall N (π / 2) s *
          cos (θ + swing e N (π / 2) s)) / (2 * sin (θ + swing e N (π / 2) s)) := by field_simp
    rw [k1]
    refine div_pos ?_ (by positivity)
    rw [sin_add, cos_add]
    have k2 := mul_nonneg cθ (sub_nonneg.2 x3)
    have k3 := mul_nonneg (mul_nonneg g0.le cθ) sx
    have k4 := mul_nonneg (mul_nonneg t0 sθ.le) sx
    have k5 := mul_pos (mul_pos g0 sθ) cx
    nlinarith
  · rw [le_div_iff₀ (by positivity), sin_add, cos_add]
    have k2 := mul_nonneg sθ.le (sub_nonneg.2 x4)
    have k3 := mul_nonneg cθ cx.le
    have k4 := mul_nonneg (mul_nonneg (mul_nonneg g0.le t0) cθ) sx
    nlinarith

lemma hasDerivAt_hcot {x : ℝ} (h : sin x ≠ 0) : HasDerivAt hcot (-(1 / 2) - 2 * hcot x ^ 2) x := by
  refine ((hasDerivAt_cos x).fun_div ((hasDerivAt_sin x).const_mul 2) (by positivity)).congr_deriv ?_
  unfold hcot
  field_simp

/-- The function of `hasDerivAt_passage`. -/
noncomputable def margin (e N θ s : ℝ) : ℝ :=
  hcot (θ + swing e N (π / 2) s) / (incl e N (π / 2) s * (incl e N (π / 2) s -
    fall N (π / 2) s * hcot (θ + swing e N (π / 2) s))) -
  (hcot θ - incl e N (π / 2) s * fall N (π / 2) s) /
    (incl e N (π / 2) s * (incl e N (π / 2) s + hcot θ * fall N (π / 2) s)) + loss e N s

/-- **The way through a cap.** -/
theorem margin_nonneg (hb : b ^ 2 = 1 - e) (hb1 : 1 < b) (hb2 : b ≤ 2) (hN : 0 < cos N)
    (hC : 0 < sin N) (h0 : 0 ≤ s) (h1 : s < π / 2) (hcap : (b + 1) ^ 2 * rad N (π / 2) s ≤ 1)
    (hθ : 0 < θ) (hθ1 : θ ≤ π / 2) : 0 ≤ margin e N θ s := by
  have he : e < 0 := by nlinarith
  have he1 : e < 1 := by linarith
  have hpi := pi_pos
  have hS : 0 < clairaut N (π / 2) := by rw [clairaut_vertex]; exact hN
  have sθ : 0 < sin θ := sin_pos_of_pos_of_lt_pi hθ (by linarith)
  have hν : 0 ≤ hcot θ := div_nonneg (cos_nonneg_of_mem_Icc ⟨by linarith, hθ1⟩) (by positivity)
  have sub : ∀ u ∈ Icc 0 s, u < π / 2 ∧ (b + 1) ^ 2 * rad N (π / 2) u ≤ 1 := fun u hu =>
    ⟨hu.2.trans_lt h1,
      (mul_le_mul_of_nonneg_left (rad_vertex_mono h0 hu.1 hu.2 h1.le) (sq_nonneg _)).trans hcap⟩
  have hd : ∀ u ∈ Icc 0 s, HasDerivAt (margin e N θ) _ u := fun u hu => by
    obtain ⟨w1, w2, w3, _⟩ := cap_bounds hb hb1 hb2 hN hC hu.1 (sub u hu).1 (sub u hu).2
    obtain ⟨v1, v2, v3⟩ := cap_bounds' hb hb1 hb2 hN hC hu.1 (sub u hu).1 (sub u hu).2 hθ hθ1
    refine hasDerivAt_passage (t := fall N (π / 2)) (g := incl e N (π / 2))
      (V := fun u => hcot (θ + swing e N (π / 2) u)) (k := gath e N (π / 2) u)
      (hasDerivAt_fall he1 hS u) (hasDerivAt_incl he1 hS u) ?_ (hasDerivAt_loss he1 hN hC w1) w2.ne'
      v2.ne' (by positivity)
    exact ((hasDerivAt_hcot v1.ne').comp u ((hasDerivAt_swing_arc (e := e) hS u).const_add θ)).congr_deriv
      (mul_comm _ _)
  have F0 : margin e N θ 0 = 0 := by
    have z1 : fall N (π / 2) 0 = 0 := by unfold fall; rw [rise'_vertex]; simp
    have z2 : loss e N 0 = 0 := by simp [loss, lens_zero]
    simp only [margin, z1, z2, swing_zero, add_zero, mul_zero, sub_zero, zero_mul, sub_self]
  refine nonneg_of_barrier (M := 0) h0 (fun u hu => (hd u hu).continuousAt.continuousWithinAt)
    (fun u hu => hd u ⟨hu.1.le, hu.2.le⟩) F0.ge fun u hu hneg => ?_
  have hu' : u ∈ Icc 0 s := ⟨hu.1.le, hu.2.le⟩
  obtain ⟨w1, w2, w3, w4, _⟩ := cap_bounds hb hb1 hb2 hN hC hu'.1 (sub u hu').1 (sub u hu').2
  obtain ⟨v1, v2, v3⟩ := cap_bounds' hb hb1 hb2 hN hC hu'.1 (sub u hu').1 (sub u hu').2 hθ hθ1
  rw [zero_mul]
  refine mul_nonneg (pace_pos he1 hS).le (passage_nonneg w2 w3 hν (gath_nonneg he1 hS) ?_ w4 v2 v3 hneg)
  have : 0 ≤ tan u := tan_nonneg_of_nonneg_of_le_pi_div_two hu.1.le (hu.2.le.trans h1.le)
  have h5 := lens_nonneg (N := N) he.le hu.1.le
  have h6 := vel_pos (β := N) (α := π / 2) (τ := u) he1
  unfold loss; positivity

end passage

end Crossings
