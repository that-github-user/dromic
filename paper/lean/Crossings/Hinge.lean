import Crossings.Path

/-!
# Hinges with short sides

Two geodesics start in the same point of a prolate ellipsoid. If their lengths are at most `π b / 2` and
`π / b`, then their ends are not farther apart than on a sphere with the radius `b`. For the proof the
great circle between the ends on the sphere is copied to the ellipsoid, and `field_mem` shows that the
copy is not longer.
-/

open Real Set Filter Topology Asymptotics

namespace Crossings

/-! ### The arc that belongs to a length -/

/-- The derivative of a function that is defined by an equation. -/
lemma hasDerivAt_of_equation {F : ℝ → ℝ → ℝ} {w : ℝ × ℝ → ℝ} {s g : ℝ → ℝ} {R' x₀ : ℝ}
    (hF : ∀ x t, HasDerivAt (F x) (w (x, t)) t) (h1 : ∀ x t, 1 ≤ w (x, t)) (hw : Continuous w)
    (hs : ∀ x, F x (s x) = g x) (hR : HasDerivAt (fun x => g x - F x (s x₀)) R' x₀) :
    HasDerivAt s (R' / w (x₀, s x₀)) x₀ := by
  have hw0 : 0 < w (x₀, s x₀) := one_pos.trans_le (h1 _ _)
  -- `F x` grows at least as fast as its argument
  have grow : ∀ x, ∀ {a b : ℝ}, a ≤ b → b - a ≤ F x b - F x a := fun x {a b} hab => by
    have := le_of_hasDerivAt_nonneg (F := fun t => F x t - t) hab
      (fun t => (hF x t).sub (hasDerivAt_id' t)) fun t _ => by linarith [h1 x t]
    linarith
  have lip : ∀ x, |s x - s x₀| ≤ |g x - F x (s x₀)| := fun x => by
    rw [← hs x]
    rcases le_total (s x₀) (s x) with h | h
    · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith [grow x h])]
      exact grow x h
    · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith [grow x h])]
      linarith [grow x h]
  have hR0 : g x₀ - F x₀ (s x₀) = 0 := by rw [hs]; ring
  have hO : (fun x => s x - s x₀) =O[𝓝 x₀] fun x => x - x₀ := by
    refine (IsBigO.of_bound 1 (Eventually.of_forall fun x => ?_)).trans hR.isBigO_sub
    rw [one_mul, Real.norm_eq_abs, Real.norm_eq_abs, hR0, sub_zero]
    exact lip x
  have hcont : Tendsto s (𝓝 x₀) (𝓝 (s x₀)) := by
    have h := hO.trans_tendsto (g'' := fun x => x - x₀) (by
      have : Continuous fun x : ℝ => x - x₀ := by fun_prop
      simpa using this.tendsto x₀)
    simpa using h.add_const (s x₀)
  have ho : (fun x => g x - F x (s x₀) - w (x₀, s x₀) * (s x - s x₀)) =o[𝓝 x₀]
      fun x => s x - s x₀ := by
    rw [isLittleO_iff]
    intro c hc
    obtain ⟨δ, hδ, h⟩ := Metric.continuousAt_iff.1 (hw.continuousAt (x := (x₀, s x₀))) c hc
    filter_upwards [Metric.ball_mem_nhds x₀ hδ, hcont (Metric.ball_mem_nhds (s x₀) hδ)] with x hx hx'
    have hx2 : |s x - s x₀| < δ := by simpa [Real.dist_eq] using hx'
    rw [← hs x]
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (C := c) (s := uIcc (s x₀) (s x))
      (f := fun t => F x t - w (x₀, s x₀) * t) (f' := fun t => w (x, t) - w (x₀, s x₀) * 1)
      (fun t _ => ((hF x t).fun_sub ((hasDerivAt_id' t).const_mul _)).hasDerivWithinAt)
      (fun t ht => by
        rw [mul_one]
        refine le_of_lt (h ?_)
        have h3 : |t - s x₀| ≤ |s x - s x₀| := by
          have := abs_sub_left_of_mem_uIcc ht
          exact this
        rw [Prod.dist_eq]
        exact max_lt hx (by rw [Real.dist_eq]; exact h3.trans_lt hx2))
      (convex_uIcc _ _) left_mem_uIcc right_mem_uIcc
    refine le_trans (le_of_eq ?_) this
    congr 1; ring
  rw [hasDerivAt_iff_isLittleO]
  have h2 := (hasDerivAt_iff_isLittleO.1 hR).sub (ho.trans_isBigO hO)
  refine (h2.const_mul_left (w (x₀, s x₀))⁻¹).congr_left fun x => ?_
  rw [hR0]
  simp only [smul_eq_mul]
  field_simp
  ring

section arcs

variable {e β α : ℝ}

lemma sub_le_reach_sub (he : e ≤ 0) {u v : ℝ} (h : u ≤ v) :
    v - u ≤ reach e β α v - reach e β α u := by
  have := le_of_hasDerivAt_nonneg (F := fun t => reach e β α t - t) h
    (fun t => (hasDerivAt_reach_arc t).sub (hasDerivAt_id' t)) fun t _ => by
      linarith [one_le_vel (β := β) (α := α) he t]
  linarith

lemma surjective_reach (he : e ≤ 0) : Function.Surjective (reach e β α) := by
  have hc : Continuous (reach e β α) :=
    continuous_iff_continuousAt.2 fun t => (hasDerivAt_reach_arc t).continuousAt
  refine hc.surjective (tendsto_atTop_mono' _ ?_ tendsto_id) (tendsto_atBot_mono' _ ?_ tendsto_id)
  · filter_upwards [eventually_ge_atTop 0] with t ht
    have := sub_le_reach_sub (β := β) (α := α) he ht
    rw [reach_zero] at this
    simpa using this
  · filter_upwards [eventually_le_atBot 0] with t ht
    have := sub_le_reach_sub (β := β) (α := α) he ht
    rw [reach_zero] at this
    simp only [id_eq]; linarith

/-- The arc at which the geodesic has the length `s`. -/
noncomputable def arcAt (e β α s : ℝ) : ℝ := Function.invFun (reach e β α) s

lemma reach_arcAt (he : e ≤ 0) (s : ℝ) : reach e β α (arcAt e β α s) = s :=
  Function.invFun_eq (surjective_reach he s)

lemma arcAt_reach (he : e ≤ 0) (τ : ℝ) : arcAt e β α (reach e β α τ) = τ :=
  (strictMono_reach (by linarith)).injective (reach_arcAt he _)

lemma arcAt_nonneg (he : e ≤ 0) {s : ℝ} (hs : 0 ≤ s) : 0 ≤ arcAt e β α s := by
  refine (strictMono_reach (e := e) (β := β) (α := α) (by linarith)).le_iff_le.1 ?_
  rwa [reach_zero, reach_arcAt he]

lemma hasDerivAt_arcAt (he : e ≤ 0) {g : ℝ → ℝ} {g' x : ℝ} (hg : HasDerivAt g g' x) :
    HasDerivAt (fun x => arcAt e β x (g x))
      ((g' - clairaut β x * shear e β x (arcAt e β x (g x))) / vel e β x (arcAt e β x (g x))) x := by
  have he' : e < 1 := by linarith
  refine hasDerivAt_of_equation (F := fun x t => reach e β x t) (w := fun p => vel e β p.1 p.2)
    (fun x t => hasDerivAt_reach_arc t) (fun x t => one_le_vel he t) continuous_vel
    (fun x => reach_arcAt he _) ?_
  exact (hg.fun_sub (hasDerivAt_reach he' (hasDerivAt_id' x) (hasDerivAt_const x _))).congr_deriv
    (by ring)

end arcs

/-! ### The great circle between the ends of a hinge -/

/-- The half-angle formula. -/
lemma two_arctan {P R : ℝ} (h : P ^ 2 + R ^ 2 = 1) (hR : 0 ≤ R) (hP : -1 < P) :
    2 * arctan (R / (1 + P)) = arccos P := by
  have hP1 : P ≤ 1 := by nlinarith [sq_nonneg R]
  set ψ := arccos P with hψ
  have h1 : cos ψ = P := cos_arccos hP.le hP1
  have h2 : sin ψ = R := by
    rw [hψ, sin_arccos, show 1 - P ^ 2 = R ^ 2 by linarith, sqrt_sq hR]
  have h3 : 0 ≤ ψ := arccos_nonneg _
  have h4 : ψ < π := by
    refine (arccos_le_pi _).lt_of_ne fun h => ?_
    rw [← hψ] at h
    rw [h, cos_pi] at h1; linarith
  have h5 : 0 < cos (ψ / 2) := cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], by linarith⟩
  have h6 : R / (1 + P) = tan (ψ / 2) := by
    have e1 := cos_sq (ψ / 2)
    have e2 := sin_two_mul (ψ / 2)
    rw [show 2 * (ψ / 2) = ψ by ring] at e1 e2
    rw [tan_eq_sin_div_cos, div_eq_div_iff (by linarith) h5.ne', ← h2, ← h1, e2]
    linear_combination (2 * sin (ψ / 2)) * e1
  rw [h6, arctan_tan (by linarith) (by linarith)]; ring

/-- The reciprocal of the tangent of the distance from the vertex, on a great circle. -/
noncomputable def cotDist (A B t : ℝ) : ℝ := A * cos t + B * sin t

section model

variable {A B : ℝ}

lemma hasDerivAt_cotDist (t : ℝ) : HasDerivAt (cotDist A B) (cotDist B (-A) t) t := by
  refine (((hasDerivAt_cos t).const_mul A).fun_add ((hasDerivAt_sin t).const_mul B)).congr_deriv ?_
  unfold cotDist; ring

lemma cotDist_sq (t : ℝ) : cotDist A B t ^ 2 + cotDist B (-A) t ^ 2 = A ^ 2 + B ^ 2 := by
  unfold cotDist; linear_combination (A ^ 2 + B ^ 2) * sin_sq_add_cos_sq t

/-- The square of `1 / sin ρ`, where `ρ` is the distance from the vertex. -/
lemma chord_sq {r : ℝ} (hA : cos r = A * sin r) (t : ℝ) :
    (cos r * cotDist A B t + sin r * cos t) ^ 2 + (sin r * sin t) ^ 2 * (1 + A ^ 2 + B ^ 2) =
      1 + cotDist A B t ^ 2 := by
  have hr := sin_sq_add_cos_sq r
  have ht := sin_sq_add_cos_sq t
  have hk := cotDist_sq (A := A) (B := B) t
  have h1 : A = cotDist A B t * cos t - cotDist B (-A) t * sin t := by
    unfold cotDist; linear_combination (-A) * ht
  rw [show (1 + A ^ 2 + B ^ 2) = 1 + (cotDist A B t ^ 2 + cotDist B (-A) t ^ 2) by rw [hk]; ring]
  generalize cotDist A B t = k at *
  generalize cotDist B (-A) t = k' at *
  subst h1
  rw [hA] at hr ⊢
  linear_combination (1 + k ^ 2) * hr + (sin r ^ 2 * (1 + k ^ 2)) * ht

/-- The length along a great circle that starts at the distance `r` from the vertex. -/
lemma hasDerivAt_length {r : ℝ} (hA : cos r = A * sin r) {t : ℝ}
    (hP : 0 < √(1 + cotDist A B t ^ 2) + (cos r * cotDist A B t + sin r * cos t)) :
    HasDerivAt (fun t => 2 * arctan (sin r * sin t * √(1 + A ^ 2 + B ^ 2) /
      (√(1 + cotDist A B t ^ 2) + (cos r * cotDist A B t + sin r * cos t))))
      (√(1 + A ^ 2 + B ^ 2) / (1 + cotDist A B t ^ 2)) t := by
  have hk := hasDerivAt_cotDist (A := A) (B := B) t
  have h0 : ∀ x : ℝ, 0 < 1 + x ^ 2 := fun x => by positivity
  have hq := ((hk.fun_pow 2).const_add 1).sqrt (h0 _).ne'
  have hs := sqrt_pos.2 (h0 (cotDist A B t))
  have hs2 := sq_sqrt (h0 (cotDist A B t)).le
  have hQ2 := sq_sqrt (show 0 ≤ 1 + A ^ 2 + B ^ 2 by positivity)
  have hr := sin_sq_add_cos_sq r
  have ht := sin_sq_add_cos_sq t
  have hc := chord_sq (A := A) (B := B) hA t
  have h1 : A = cotDist A B t * cos t - cotDist B (-A) t * sin t := by
    unfold cotDist; linear_combination (-A) * ht
  have hN := ((hasDerivAt_sin t).const_mul (sin r)).mul_const (√(1 + A ^ 2 + B ^ 2))
  have hM := (hk.const_mul (cos r)).fun_add ((hasDerivAt_cos t).const_mul (sin r))
  refine ((hN.fun_div (hq.fun_add hM) hP.ne').arctan.const_mul 2).congr_deriv ?_
  generalize √(1 + A ^ 2 + B ^ 2) = Q at *
  generalize √(1 + cotDist A B t ^ 2) = q at *
  generalize cotDist A B t = k at *
  generalize cotDist B (-A) t = k' at *
  rw [← hQ2, ← hs2] at hc
  rw [← hs2]
  have hD : 1 + (sin r * sin t * Q / (q + (cos r * k + sin r * cos t))) ^ 2 =
      2 * q / (q + (cos r * k + sin r * cos t)) := by
    have := hP.ne'
    field_simp
    linear_combination hc
  rw [hD]
  have := hP.ne'
  push_cast
  field_simp
  linear_combination Q * (sin r * cos t) * hs2 + Q * (-(k * sin r) - q * cos r * sin r) * h1 +
    Q * (-k - q * cos r) * hA + Q * q * hr + Q * q * sin r ^ 2 * ht

end model

/-! ### The comparison -/

/-- A hinge with the angle `θ` between `0` and `π`. -/
theorem Linked.hinge_aux {f β l α θ r t : ℝ} (hf : f ≤ 0) (hr : 0 < r) (hr' : r ≤ π / 2)
    (hr2 : (1 - f) ^ 2 * r ≤ π) (ht : 0 < t) (ht' : t ≤ π / 2) (ht2 : (1 - f) ^ 2 * t ≤ π) (hθ : 0 < θ)
    (hθ' : θ < π) :
    Linked f (Crossings.ray f β l α (arcAt (ecc f) β α ((1 - f) * r)))
      (Crossings.ray f β l (α + θ) (arcAt (ecc f) β (α + θ) ((1 - f) * t)))
      ((1 - f) * arccos (cos r * cos t + sin r * sin t * cos θ)) := by
  have hb : 0 < 1 - f := by linarith
  have hb2 : (1 - f) ^ 2 = 1 - ecc f := by unfold ecc; ring
  have he : ecc f ≤ 0 := by unfold ecc; nlinarith
  have hf1 : f < 1 := by linarith
  have hsr : 0 < sin r := sin_pos_of_pos_of_lt_pi hr (by linarith [pi_pos])
  have hst : 0 < sin t := sin_pos_of_pos_of_lt_pi ht (by linarith [pi_pos])
  have hcr : 0 ≤ cos r := cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], hr'⟩
  have hct : 0 ≤ cos t := cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], ht'⟩
  have hsθ : 0 < sin θ := sin_pos_of_pos_of_lt_pi hθ hθ'
  obtain ⟨A, hAdef⟩ : ∃ A, A = cos r / sin r := ⟨_, rfl⟩
  obtain ⟨B, hBdef⟩ : ∃ B, B = (cos t / sin t - A * cos θ) / sin θ := ⟨_, rfl⟩
  have hA : cos r = A * sin r := by rw [hAdef]; field_simp
  have hA0 : cotDist A B 0 = cos r / sin r := by simp [cotDist, hAdef]
  have hAθ : cotDist A B θ = cos t / sin t := by unfold cotDist; rw [hBdef]; field_simp; ring
  -- On the great circle the distance from the vertex is at most `π / 2`
  have hk0 : ∀ x ∈ Icc 0 θ, 0 ≤ cotDist A B x := fun x hx => by
    have h1 : cotDist A B x = (A * sin (θ - x) + cos t / sin t * sin x) / sin θ := by
      unfold cotDist; rw [hBdef, sin_sub]; field_simp; ring
    rw [h1]
    have h2 : 0 ≤ sin (θ - x) :=
      sin_nonneg_of_nonneg_of_le_pi (by linarith [hx.2]) (by linarith [hx.1])
    have h3 : 0 ≤ sin x := sin_nonneg_of_nonneg_of_le_pi hx.1 (by linarith [hx.2])
    have h4 : 0 ≤ A := by rw [hAdef]; positivity
    positivity
  set ρ : ℝ → ℝ := fun x => π / 2 - arctan (cotDist A B x) with hρ
  -- and not larger than the longer side
  have hρM : ∀ x ∈ Icc 0 θ, (1 - f) ^ 2 * ρ x ≤ π := fun x hx => by
    set M := max r t with hM
    have M0 : 0 < M := hr.trans_le (le_max_left _ _)
    have M1 : M ≤ π / 2 := max_le hr' ht'
    have sM : 0 < sin M := sin_pos_of_pos_of_lt_pi M0 (by linarith [pi_pos])
    have cM : 0 ≤ cos M := cos_nonneg_of_mem_Icc ⟨by linarith [pi_pos], M1⟩
    have cot : ∀ y, 0 < y → y ≤ M → cos M / sin M ≤ cos y / sin y := fun y y0 yM => by
      have sy : 0 < sin y := sin_pos_of_pos_of_lt_pi y0 (by linarith [pi_pos])
      rw [div_le_div_iff₀ sM sy]
      have := sin_nonneg_of_nonneg_of_le_pi (x := M - y) (by linarith) (by linarith [pi_pos])
      rw [sin_sub] at this; linarith
    have h1 : cotDist A B x = (A * sin (θ - x) + cos t / sin t * sin x) / sin θ := by
      unfold cotDist; rw [hBdef, sin_sub]; field_simp; ring
    have h2 : 0 ≤ sin (θ - x) :=
      sin_nonneg_of_nonneg_of_le_pi (by linarith [hx.2]) (by linarith [hx.1])
    have h3 : 0 ≤ sin x := sin_nonneg_of_nonneg_of_le_pi hx.1 (by linarith [hx.2])
    have h4 : sin θ ≤ sin (θ - x) + sin x := by
      have : sin θ = sin (θ - x) * cos x + cos (θ - x) * sin x := by rw [← sin_add]; congr 1; ring
      rw [this]
      nlinarith [cos_le_one x, cos_le_one (θ - x)]
    have m0 : 0 ≤ cos M / sin M := by positivity
    have h5 : cos M / sin M ≤ cotDist A B x := by
      rw [h1, le_div_iff₀ hsθ]
      have k1 := cot r hr (le_max_left _ _)
      have k2 := cot t ht (le_max_right _ _)
      rw [← hAdef] at k1
      nlinarith [mul_le_mul_of_nonneg_right k1 h2, mul_le_mul_of_nonneg_right k2 h3,
        mul_le_mul_of_nonneg_left h4 m0]
    have h6 : ρ x ≤ M := by
      have h7 : arctan (cos M / sin M) = π / 2 - M := by
        have : cos M / sin M = tan (π / 2 - M) := by
          rw [tan_eq_sin_div_cos, sin_pi_div_two_sub, cos_pi_div_two_sub]
        rw [this, arctan_tan (by linarith [pi_pos]) (by linarith)]
      have := arctan_mono h5
      simp only [hρ]; linarith
    refine (mul_le_mul_of_nonneg_left h6 (sq_nonneg _)).trans ?_
    rcases max_cases r t with ⟨h7, _⟩ | ⟨h7, _⟩ <;> rw [hM, h7] <;> assumption
  have hρd : ∀ x, HasDerivAt ρ (-(cotDist B (-A) x / (1 + cotDist A B x ^ 2))) x := fun x =>
    ((hasDerivAt_cotDist x).arctan.const_sub (π / 2)).congr_deriv (by ring)
  -- The copy of the great circle
  set s : ℝ → ℝ := fun x => arcAt (ecc f) β x ((1 - f) * ρ (x - α)) with hs
  have hsd : ∀ x, HasDerivAt s (((1 - f) * -(cotDist B (-A) (x - α) / (1 + cotDist A B (x - α) ^ 2)) -
      clairaut β x * shear (ecc f) β x (s x)) / vel (ecc f) β x (s x)) x := fun x => by
    refine hasDerivAt_arcAt he ?_
    have := (hρd (x - α)).comp x ((hasDerivAt_id' x).sub_const α)
    exact (this.const_mul (1 - f)).congr_deriv (by ring)
  have hP : ∀ x ∈ Icc 0 θ, 0 < √(1 + cotDist A B x ^ 2) +
      (cos r * cotDist A B x + sin r * cos x) := fun x hx => by
    have h1 : 1 ≤ √(1 + cotDist A B x ^ 2) :=
      le_sqrt_of_sq_le (by nlinarith [sq_nonneg (cotDist A B x)])
    have h2 : 0 ≤ cos r * cotDist A B x := mul_nonneg hcr (hk0 x hx)
    have h3 : cos π < cos x := cos_lt_cos_of_nonneg_of_le_pi hx.1 le_rfl (hx.2.trans_lt hθ')
    rw [cos_pi] at h3
    have h4 := sin_le_one r
    nlinarith
  have path := Linked.of_deriv (f := f) (l := (1 - f) * arccos (cos r * cos t + sin r * sin t * cos θ))
    (c := fun x => Crossings.ray f β l x (s x)) (p := α) (q := α + θ)
    (L := fun x => (1 - f) * (2 * arctan (sin r * sin (x - α) * √(1 + A ^ 2 + B ^ 2) /
      (√(1 + cotDist A B (x - α) ^ 2) + (cos r * cotDist A B (x - α) + sin r * cos (x - α))))))
    (by linarith) (fun x _ => hasDerivAt_ray hf1 (hasDerivAt_id' x) (hsd x))
    (fun x hx => by
      have := (hasDerivAt_length (A := A) (B := B) hA (hP (x - α) ⟨by linarith [hx.1],
        by linarith [hx.2]⟩)).comp x ((hasDerivAt_id' x).sub_const α)
      exact this.const_mul (1 - f))
    (fun x hx => by
      have hx' : x - α ∈ Icc 0 θ := ⟨by linarith [hx.1], by linarith [hx.2]⟩
      have hk := hk0 _ hx'
      have h1 : reach (ecc f) β x (s x) = (1 - f) * ρ (x - α) := reach_arcAt he _
      have hρ0 : 0 ≤ ρ (x - α) := by simp only [hρ]; linarith [arctan_lt_pi_div_two (cotDist A B (x - α))]
      have h2 : 0 ≤ s x := arcAt_nonneg he (by positivity)
      obtain ⟨h3, h4⟩ := field_mem (β := β) (α := x) he (by linarith) hb2 h2 (by rw [h1]; positivity)
        (by rw [h1, ← mul_assoc, ← sq]; exact hρM _ hx')
      have h5 : sin (reach (ecc f) β x (s x) / (1 - f)) = 1 / √(1 + cotDist A B (x - α) ^ 2) := by
        rw [h1, mul_div_cancel_left₀ _ hb.ne']
        simp only [hρ]
        rw [sin_pi_div_two_sub, cos_arctan]
      rw [h5] at h4
      have hv := vel_pos (β := β) (α := x) (τ := s x) (ecc_lt_one hf1)
      have h6 : 0 < 1 + cotDist A B (x - α) ^ 2 := by positivity
      refine le_of_sq_le_sq ?_ (by positivity)
      rw [norm_sq_rayRate hf1, mul_one, mul_one, mul_div_cancel₀ _ hv.ne', sub_add_cancel, mul_one,
        mul_pow (1 - f) (_ / _), div_pow (√_), sq_sqrt (by positivity)]
      have h7 : field (ecc f) β x (s x) ^ 2 ≤ (1 - f) ^ 2 * (1 / (1 + cotDist A B (x - α) ^ 2)) := by
        have := pow_le_pow_left₀ h3 h4 2
        rwa [mul_pow, div_pow, one_pow, sq_sqrt h6.le] at this
      have h8 := cotDist_sq (A := A) (B := B) (x - α)
      have h9 : ((1 - f) * -(cotDist B (-A) (x - α) / (1 + cotDist A B (x - α) ^ 2))) ^ 2 +
          (1 - f) ^ 2 * (1 / (1 + cotDist A B (x - α) ^ 2)) =
          (1 - f) ^ 2 * ((1 + A ^ 2 + B ^ 2) / (1 + cotDist A B (x - α) ^ 2) ^ 2) := by
        field_simp
        linear_combination h8
      linarith)
    (fun x _ => ray_mem hf1 _ _)
    (by
      have h1 : α + θ - α = θ := by ring
      have h2 : α - α = 0 := by ring
      have hc := chord_sq (A := A) (B := B) hA θ
      have hq := sqrt_pos.2 (show 0 < 1 + cotDist A B θ ^ 2 by positivity)
      have hq2 := sq_sqrt (show 0 ≤ 1 + cotDist A B θ ^ 2 by positivity)
      have hQ2 := sq_sqrt (show 0 ≤ 1 + A ^ 2 + B ^ 2 by positivity)
      have hPθ := hP θ ⟨hθ.le, le_rfl⟩
      simp only [h1, h2, sin_zero, mul_zero, zero_mul, zero_div, arctan_zero, sub_zero]
      refine mul_le_mul_of_nonneg_left (le_of_eq ?_) hb.le
      have h3 := two_arctan (P := (cos r * cotDist A B θ + sin r * cos θ) / √(1 + cotDist A B θ ^ 2))
        (R := sin r * sin θ * √(1 + A ^ 2 + B ^ 2) / √(1 + cotDist A B θ ^ 2))
        (by
          rw [div_pow, div_pow, hq2, ← add_div, mul_pow (sin r * sin θ), hQ2, hc]
          exact div_self (by positivity))
        (by positivity)
        (by rw [lt_div_iff₀ hq]; linarith)
      have h4 : sin r * sin θ * √(1 + A ^ 2 + B ^ 2) / √(1 + cotDist A B θ ^ 2) /
          (1 + (cos r * cotDist A B θ + sin r * cos θ) / √(1 + cotDist A B θ ^ 2)) =
          sin r * sin θ * √(1 + A ^ 2 + B ^ 2) /
            (√(1 + cotDist A B θ ^ 2) + (cos r * cotDist A B θ + sin r * cos θ)) := by
        field_simp
      rw [← h4, h3]
      congr 1
      have h5 : √(1 + cotDist A B θ ^ 2) = 1 / sin t := by
        rw [hAθ, sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
        field_simp
        linear_combination sin_sq_add_cos_sq t
      rw [h5, hAθ]
      field_simp)
  convert path using 2
  · simp only [hs, sub_self, hρ, hA0]
    congr 2
    have : cos r / sin r = tan (π / 2 - r) := by
      rw [tan_eq_sin_div_cos, sin_pi_div_two_sub, cos_pi_div_two_sub]
    rw [this, arctan_tan (by linarith [pi_pos]) (by linarith)]; ring
  · simp only [hs, add_sub_cancel_left, hρ, hAθ]
    congr 2
    have : cos t / sin t = tan (π / 2 - t) := by
      rw [tan_eq_sin_div_cos, sin_pi_div_two_sub, cos_pi_div_two_sub]
    rw [this, arctan_tan (by linarith [pi_pos]) (by linarith)]; ring

section congruence

variable {f e β l α α' : ℝ}

lemma rise_congr (h : cos α = cos α') (τ : ℝ) : rise β α τ = rise β α' τ := by
  unfold rise; rw [h]

lemma vel_congr (h : cos α = cos α') (τ : ℝ) : vel e β α τ = vel e β α' τ := by
  unfold vel; rw [rise_congr h]

lemma reach_congr (h : cos α = cos α') (τ : ℝ) : reach e β α τ = reach e β α' τ := by
  unfold reach; simp only [vel_congr h]

lemma arcAt_congr (h : cos α = cos α') (s : ℝ) : arcAt e β α s = arcAt e β α' s := by
  unfold arcAt; rw [show reach e β α = reach e β α' from funext (reach_congr h)]

lemma twist_congr (h : cos α = cos α') (h' : sin α = sin α') (τ : ℝ) :
    twist e β α τ = twist e β α' τ := by
  unfold twist clairaut; simp only [vel_congr h, h']

/-- Azimuths that differ by whole revolutions belong to the same geodesic. -/
lemma ray_congr (h : cos α = cos α') (h' : sin α = sin α') (τ : ℝ) :
    ray f β l α τ = ray f β l α' τ := by
  unfold ray fore side; rw [twist_congr h h', rise_congr h, h, h']

/-- All rays start in the same point. -/
lemma ray_start (α α' : ℝ) : ray f β l α 0 = ray f β l α' 0 := by
  unfold ray fore side rise; simp [twist_zero]

lemma arcAt_zero (he : e ≤ 0) : arcAt e β α 0 = 0 := by
  have := arcAt_reach (β := β) (α := α) he 0
  rwa [reach_zero] at this

end congruence

/-- **Hinges with short sides.** Two geodesics start in the same point with the azimuths `α₁` and
`α₂`. Their lengths are `b r` and `b t` with `r` and `t` between `0` and `π / 2`, and at most `π / b`. Then
their ends are not farther apart than on a sphere with the radius `b`. -/
theorem Linked.hinge {f β l α₁ α₂ r t : ℝ} (hf : f ≤ 0) (hr : 0 ≤ r) (hr' : r ≤ π / 2)
    (hr2 : (1 - f) ^ 2 * r ≤ π) (ht : 0 ≤ t) (ht' : t ≤ π / 2) (ht2 : (1 - f) ^ 2 * t ≤ π) :
    Linked f (Crossings.ray f β l α₁ (arcAt (ecc f) β α₁ ((1 - f) * r)))
      (Crossings.ray f β l α₂ (arcAt (ecc f) β α₂ ((1 - f) * t)))
      ((1 - f) * arccos (cos r * cos t + sin r * sin t * cos (α₁ - α₂))) := by
  have hb : 0 < 1 - f := by linarith
  have hf1 : f < 1 := by linarith
  have he : ecc f ≤ 0 := by unfold ecc; nlinarith
  have hpi := pi_pos
  rcases hr.eq_or_lt with hr0 | hr0
  · -- The first side is a point
    subst hr0
    have h := Linked.ray (β := β) (l₀ := l) hf1 α₂ 0 (arcAt (ecc f) β α₂ ((1 - f) * t))
    rw [reach_zero, reach_arcAt he, sub_zero, abs_of_nonneg (by positivity)] at h
    rw [mul_zero, arcAt_zero he, ray_start α₁ α₂]
    refine h.mono (le_of_eq ?_)
    rw [cos_zero, sin_zero, one_mul, zero_mul, zero_mul, add_zero, arccos_cos ht (by linarith)]
  rcases ht.eq_or_lt with ht0 | ht0
  · subst ht0
    have h := Linked.ray (β := β) (l₀ := l) hf1 α₁ (arcAt (ecc f) β α₁ ((1 - f) * r)) 0
    rw [reach_zero, reach_arcAt he, zero_sub, abs_neg, abs_of_nonneg (by positivity)] at h
    rw [mul_zero, arcAt_zero he, ray_start α₂ α₁]
    refine h.mono (le_of_eq ?_)
    rw [cos_zero, sin_zero, mul_one, mul_zero, zero_mul, add_zero, arccos_cos hr (by linarith)]
  -- The angle between the sides
  obtain ⟨θ, hθ0, hθπ, hθ⟩ : ∃ θ, 0 ≤ θ ∧ θ ≤ π ∧ cos θ = cos (α₁ - α₂) :=
    ⟨arccos (cos (α₁ - α₂)), arccos_nonneg _, arccos_le_pi _,
      cos_arccos (neg_one_le_cos _) (cos_le_one _)⟩
  rw [← hθ]
  -- It is enough to know one of both orders
  have main : ∀ {α α' r t : ℝ}, 0 < r → r ≤ π / 2 → (1 - f) ^ 2 * r ≤ π → 0 < t → t ≤ π / 2 →
      (1 - f) ^ 2 * t ≤ π → cos (α + θ) = cos α' → sin (α + θ) = sin α' →
      Linked f (Crossings.ray f β l α (arcAt (ecc f) β α ((1 - f) * r)))
        (Crossings.ray f β l α' (arcAt (ecc f) β α' ((1 - f) * t)))
        ((1 - f) * arccos (cos r * cos t + sin r * sin t * cos θ)) := by
    intro α α' r t hr hr' hr2 ht ht' ht2 hc hs
    rcases hθ0.eq_or_lt with h0 | h0
    · -- Both sides lie on each other
      rw [← h0, add_zero] at hc hs
      have h := Linked.ray (β := β) (l₀ := l) hf1 α (arcAt (ecc f) β α ((1 - f) * r))
        (arcAt (ecc f) β α ((1 - f) * t))
      rw [reach_arcAt he, reach_arcAt he, ← mul_sub, abs_mul, abs_of_pos hb] at h
      rw [← ray_congr hc hs, ← arcAt_congr hc]
      refine h.mono (le_of_eq ?_)
      rw [← h0, cos_zero, mul_one, ← cos_sub, ← cos_abs, arccos_cos (abs_nonneg _), abs_sub_comm]
      rw [abs_le]; constructor <;> linarith
    rcases hθπ.eq_or_lt with h1 | h1
    · -- The sides point in opposite directions
      have h := (Linked.ray (β := β) (l₀ := l) hf1 α (arcAt (ecc f) β α ((1 - f) * r)) 0)
      have h' := (Linked.ray (β := β) (l₀ := l) hf1 α' 0 (arcAt (ecc f) β α' ((1 - f) * t)))
      rw [reach_zero, reach_arcAt he, zero_sub, abs_neg, abs_of_nonneg (by positivity)] at h
      rw [reach_zero, reach_arcAt he, sub_zero, abs_of_nonneg (by positivity)] at h'
      rw [ray_start α α'] at h
      refine (h.trans h').mono (le_of_eq ?_)
      rw [h1, cos_pi, mul_neg_one, ← sub_eq_add_neg, ← cos_add, arccos_cos (by linarith) (by linarith)]
      ring
    · have h := Linked.hinge_aux (β := β) (l := l) (α := α) hf hr hr' hr2 ht ht' ht2 h0 h1
      rwa [ray_congr hc hs, arcAt_congr hc] at h
  obtain ⟨k, hk | hk⟩ := cos_eq_cos_iff.1 hθ
  · have h := main (α := α₂) (α' := α₁) ht0 ht' ht2 hr0 hr' hr2
      (by rw [show α₂ + θ = α₁ + (-k : ℤ) * (2 * π) by push_cast; linarith, cos_add_int_mul_two_pi])
      (by rw [show α₂ + θ = α₁ + (-k : ℤ) * (2 * π) by push_cast; linarith, sin_add_int_mul_two_pi])
    refine h.symm.mono (le_of_eq ?_)
    rw [mul_comm (cos t), mul_comm (sin t)]
  · exact main (α := α₁) (α' := α₂) hr0 hr' hr2 ht0 ht' ht2
      (by rw [show α₁ + θ = α₂ + (k : ℤ) * (2 * π) by linarith, cos_add_int_mul_two_pi])
      (by rw [show α₁ + θ = α₂ + (k : ℤ) * (2 * π) by linarith, sin_add_int_mul_two_pi])

end Crossings
