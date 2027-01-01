import Crossings.Family

/-!
# The smallest lower bound

The lower bound of the length of a curve is a function of the constant of Clairaut `S`. Its smallest
value belongs to the geodesic that joins both points and whose longitude is at most `π`.
-/

open Real Set Filter Topology

namespace Crossings

variable {e β γ Λ : ℝ}

/-- The lower bound for a curve that turns at the latitude with the distance `S` from the axis. -/
noncomputable def bound (e β γ Λ S : ℝ) : ℝ :=
  S * Λ + (half e (northOf S) - S * turn e S (northOf S)) - (action e S β + action e S γ)

lemma continuous_northOf : Continuous northOf := by unfold northOf; fun_prop

lemma continuous_turn : Continuous fun S => turn e S (northOf S) := by
  have h : Continuous fun S => lag e (northOf S) π := by
    unfold lag
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
      (f := fun S t => 1 / (1 + ww e (northOf S) t)) ?_ _ _
    have hw : Continuous fun p : ℝ × ℝ => ww e (northOf p.1) p.2 := by
      have := continuous_northOf
      unfold ww dd; fun_prop
    exact continuous_const.div (continuous_const.add hw) fun p => by
      have := ww_nonneg (e := e) (C := northOf p.1) (σ := p.2)
      positivity
  unfold turn; fun_prop

lemma continuous_half : Continuous fun S => half e (northOf S) := by
  unfold half len
  refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous'
    (f := fun S t => ww e (northOf S) t) ?_ _ _
  have := continuous_northOf
  unfold ww dd; fun_prop

lemma continuous_bound : Continuous (bound e β γ Λ) := by
  have h1 := continuous_action (e := e) β
  have h2 := continuous_action (e := e) γ
  have h3 := continuous_turn (e := e)
  have h4 := continuous_half (e := e)
  unfold bound; fun_prop

lemma hasDerivAt_bound (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) {S : ℝ} (h0 : 0 < S) (h1 : S < cos β) (h2 : S < cos γ) :
    HasDerivAt (bound e β γ Λ) (Λ - over e S β γ) S := by
  have h3 : S < 1 := h1.trans_le (cos_le_one β)
  refine ((((hasDerivAt_id' S).mul_const Λ).fun_add (hasDerivAt_action_vertex he h0 h3)).fun_sub
    ((hasDerivAt_action he h0 h1 hβ).fun_add (hasDerivAt_action he h0 h2 hγ))).congr_deriv ?_
  unfold over; ring

/-- The lower bound decreases as long as the longitude `over` is larger than `Λ`. -/
lemma bound_anti (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2)) (hγ : γ ∈ Icc (-(π / 2)) (π / 2))
    {u v : ℝ} (h0 : 0 ≤ u) (huv : u ≤ v) (h1 : v ≤ cos β) (h2 : v ≤ cos γ)
    (h : ∀ S ∈ Ioo u v, Λ ≤ over e S β γ) : bound e β γ Λ v ≤ bound e β γ Λ u := by
  have hd : ∀ S ∈ Ioo u v, HasDerivAt (bound e β γ Λ) (Λ - over e S β γ) S := fun S hS =>
    hasDerivAt_bound he hβ hγ (h0.trans_lt hS.1) (hS.2.trans_le h1) (hS.2.trans_le h2)
  have hm : AntitoneOn (bound e β γ Λ) (Icc u v) := by
    refine antitoneOn_of_deriv_nonpos (convex_Icc u v) continuous_bound.continuousOn
      (fun S hS => ?_) fun S hS => ?_
    · rw [interior_Icc] at hS
      exact (hd S hS).differentiableAt.differentiableWithinAt
    · rw [interior_Icc] at hS
      rw [(hd S hS).deriv]; linarith [h S hS]
  exact hm (left_mem_Icc.2 huv) (right_mem_Icc.2 huv) huv

/-- The lower bound increases as long as the longitude `over` is smaller than `Λ`. -/
lemma bound_mono (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2)) (hγ : γ ∈ Icc (-(π / 2)) (π / 2))
    {u v : ℝ} (h0 : 0 ≤ u) (huv : u ≤ v) (h1 : v ≤ cos β) (h2 : v ≤ cos γ)
    (h : ∀ S ∈ Ioo u v, over e S β γ ≤ Λ) : bound e β γ Λ u ≤ bound e β γ Λ v := by
  have hd : ∀ S ∈ Ioo u v, HasDerivAt (bound e β γ Λ) (Λ - over e S β γ) S := fun S hS =>
    hasDerivAt_bound he hβ hγ (h0.trans_lt hS.1) (hS.2.trans_le h1) (hS.2.trans_le h2)
  have hm : MonotoneOn (bound e β γ Λ) (Icc u v) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc u v) continuous_bound.continuousOn
      (fun S hS => ?_) fun S hS => ?_
    · rw [interior_Icc] at hS
      exact (hd S hS).differentiableAt.differentiableWithinAt
    · rw [interior_Icc] at hS
      rw [(hd S hS).deriv]; linarith [h S hS]
  exact hm (left_mem_Icc.2 huv) (right_mem_Icc.2 huv) huv

/-- Below a constant with `over ≤ π` the longitude `over` is larger. -/
lemma over_ge (he : e < 1) {S₁ S₂ : ℝ} (h0 : 0 < S₁) (h12 : S₁ < S₂) (hβ : S₂ ≤ cos β)
    (hγ : S₂ ≤ cos γ) (hsum : 0 ≤ sin β + sin γ) :
    min π (over e S₂ β γ) ≤ over e S₁ β γ := by
  have h := over_antitone he h0 h12 hβ hγ hsum
  have h2 : 0 < S₂ := h0.trans h12
  rcases le_total π (over e S₂ β γ) with h3 | h3
  · refine (min_le_left _ _).trans ?_
    have : 0 ≤ S₂ * (over e S₁ β γ - π) := le_trans (mul_nonneg h0.le (by linarith)) h
    nlinarith
  · refine (min_le_right _ _).trans ?_
    nlinarith

/-- Above a constant with `over ≤ π` the longitude `over` is smaller. -/
lemma over_le (he : e < 1) {S₁ S₂ : ℝ} (h0 : 0 < S₁) (h12 : S₁ < S₂) (hβ : S₂ ≤ cos β)
    (hγ : S₂ ≤ cos γ) (hsum : 0 ≤ sin β + sin γ) (hπ : over e S₁ β γ ≤ π) :
    over e S₂ β γ ≤ over e S₁ β γ := by
  have h := over_antitone he h0 h12 hβ hγ hsum
  nlinarith

/-- **A way over the vertex.** The smallest lower bound belongs to the constant `S₁` with the right
longitude. -/
theorem bound_min_over (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) (hsum : 0 ≤ sin β + sin γ) {S₁ S : ℝ} (h1 : 0 < S₁)
    (h1β : S₁ ≤ cos β) (h1γ : S₁ ≤ cos γ) (hπ : over e S₁ β γ ≤ π) (h0 : 0 ≤ S) (hSβ : S ≤ cos β)
    (hSγ : S ≤ cos γ) :
    bound e β γ (over e S₁ β γ) S₁ ≤ bound e β γ (over e S₁ β γ) S := by
  rcases le_total S S₁ with h | h
  · refine bound_anti he hβ hγ h0 h h1β h1γ fun S' hS' => ?_
    have := over_ge he (h0.trans_lt hS'.1) hS'.2 h1β h1γ hsum
    rwa [min_eq_right hπ] at this
  · refine bound_mono he hβ hγ h1.le h hSβ hSγ fun S' hS' => ?_
    exact over_le he h1 hS'.1 (hS'.2.le.trans hSβ) (hS'.2.le.trans hSγ) hsum hπ

/-- **A meridian over the pole**, if no other geodesic with the longitude `π` exists. -/
theorem bound_min_meridian (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2))
    (hπ : ∀ S, 0 < S → S < cos β → S < cos γ → over e S β γ ≤ π) {S : ℝ} (h0 : 0 ≤ S)
    (hSβ : S ≤ cos β) (hSγ : S ≤ cos γ) : bound e β γ π 0 ≤ bound e β γ π S :=
  bound_mono he hβ hγ le_rfl h0 hSβ hSγ fun _ hS' =>
    hπ _ hS'.1 (hS'.2.trans_le hSβ) (hS'.2.trans_le hSγ)

/-- The action grows with the latitude. -/
lemma action_mono {S u v : ℝ} (h0 : 0 ≤ S) (h1 : S ≤ 1) (hu : u ∈ Icc (-(π / 2)) (π / 2))
    (hv : v ∈ Icc (-(π / 2)) (π / 2)) (hSu : S ≤ cos u) (hSv : S ≤ cos v) (huv : u ≤ v) :
    action e S u ≤ action e S v := by
  have h2 := intervalIntegrable_slope (e := e) h0 h1 hu hSu
  have h3 := intervalIntegrable_slope (e := e) h0 h1 hv hSv
  have h4 : action e S v - action e S u = ∫ t in u..v, slope e S t := by
    unfold action; rw [intervalIntegral.integral_interval_sub_left h3 h2]
  have h5 : 0 ≤ ∫ t in u..v, slope e S t :=
    intervalIntegral.integral_nonneg huv fun t _ => slope_nonneg t
  linarith

/-- The vertex has the largest action. -/
lemma action_le_vertex (he : e < 1) {S : ℝ} (h0 : 0 ≤ S) (h1 : S < 1)
    (hβ : β ∈ Icc (-(π / 2)) (π / 2)) (hSβ : S ≤ cos β) :
    2 * action e S β ≤ half e (northOf S) - S * turn e S (northOf S) := by
  rw [← action_vertex he (northOf_sq h0 h1.le) h0 (northOf_pos h0 h1)]
  have h2 : arccos S ∈ Icc (-(π / 2)) (π / 2) :=
    ⟨by linarith [arccos_nonneg S, pi_pos], arccos_le_pi_div_two.2 h0⟩
  have h3 : β ≤ arccos S := by
    rcases le_total 0 β with h | h
    · rw [← arccos_cos h (by linarith [hβ.2, pi_pos])]; exact arccos_le_arccos hSβ
    · exact h.trans (arccos_nonneg S)
  have := action_mono (e := e) h0 h1.le hβ h2 hSβ (by rw [cos_arccos (by linarith) h1.le]) h3
  linarith

/-- The longitude between the equator and a latitude is at most the one up to the vertex. -/
lemma lon_arcOf_le (he : e < 1) {S : ℝ} (h0 : 0 < S) (h1 : S ≤ 1) :
    lon e S (northOf S) (arcOf S β) ≤ turn e S (northOf S) / 2 := by
  have h := northOf_sq h0.le h1
  rw [← lon_quarter he h h0]
  have hmono : StrictMono (lon e S (northOf S)) :=
    strictMono_of_hasDerivAt_pos (hasDerivAt_lon h h0.le) fun t =>
      div_pos (mul_pos h0 (ww_pos h he)) (dd_pos h h0)
  exact hmono.monotone (arcsin_le_pi_div_two _)

/-- **A way without a vertex.** Curves that come closer to the axis are not shorter. -/
theorem bound_direct (he : e < 1) (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) (hsum : 0 ≤ sin β + sin γ) {S₁ S : ℝ} (h1 : 0 < S₁)
    (h11 : S₁ < 1) (h1β : S₁ ≤ cos β) (h1γ : S₁ ≤ cos γ)
    (hΛ : Λ = lon e S₁ (northOf S₁) (arcOf S₁ β) - lon e S₁ (northOf S₁) (arcOf S₁ γ))
    (hπ : Λ ≤ π) (h0 : 0 ≤ S) (hS : S ≤ S₁) :
    S₁ * Λ + (action e S₁ β - action e S₁ γ) ≤ bound e β γ Λ S := by
  have h2 : Λ ≤ over e S₁ β γ := by
    unfold over; linarith [lon_arcOf_le (β := β) he h1 h11.le]
  have h3 : bound e β γ Λ S₁ ≤ bound e β γ Λ S := by
    refine bound_anti he hβ hγ h0 hS h1β h1γ fun S' hS' => ?_
    exact (le_min hπ h2).trans (over_ge he (h0.trans_lt hS'.1) hS'.2 h1β h1γ hsum)
  refine le_trans ?_ h3
  have h4 := action_le_vertex he h1.le h11 hβ h1β
  unfold bound; linarith

/-- Half a revolution has at least the longitude `π`. -/
lemma pi_le_turn (he : e ≤ 0) {S C : ℝ} (hS : 0 ≤ S) : π ≤ turn e S C := by
  have h : 0 ≤ lag e C π := intervalIntegral.integral_nonneg pi_pos.le fun σ _ => by
    have := ww_nonneg (e := e) (C := C) (σ := σ); positivity
  unfold turn
  nlinarith [mul_nonneg (mul_nonneg (neg_nonneg.2 he) hS) h]

/-- **The equator.** Curves between two points of the equator are not shorter than the equator, as long as
its longitude is not larger than the one of any pass. -/
theorem bound_equator (he : e < 1) (hπ : ∀ S, 0 < S → S < 1 → Λ ≤ turn e S (northOf S)) {S : ℝ}
    (h0 : 0 ≤ S) (h1 : S ≤ 1) : Λ ≤ bound e 0 0 Λ S := by
  have hz : (0 : ℝ) ∈ Icc (-(π / 2)) (π / 2) := zero_mem_belt
  have hover : ∀ S', 0 < S' → S' < 1 → Λ ≤ over e S' 0 0 := fun S' h2 h3 => by
    unfold over arcOf
    simp only [sin_zero, zero_div, arcsin_zero, lon_zero, sub_zero]
    exact hπ S' h2 h3
  have h3 := bound_anti (e := e) (Λ := Λ) he hz hz h0 h1 (by simp) (by simp) fun S' hS' =>
    hover S' (h0.trans_lt hS'.1) hS'.2
  refine le_trans (le_of_eq ?_) h3
  have h4 : northOf 1 = 0 := by simp [northOf]
  have h5 : 0 ≤ 1 - e := by linarith
  have h6 : ∀ t, ww e 0 t = √(1 - e) := fun t => by unfold ww dd; congr 1; ring
  unfold bound half len turn lag
  rw [h4]
  simp only [h6, intervalIntegral.integral_const, smul_eq_mul, sub_zero, action,
    intervalIntegral.integral_same, one_mul, add_zero]
  have h7 := sq_sqrt h5
  have h8 : 0 < 1 + √(1 - e) := by positivity
  field_simp
  linear_combination (-π) * h7

end Crossings
