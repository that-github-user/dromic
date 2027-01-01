import Crossings.Equator

/-!
# Karney's conjecture

If two segments cross and each of them is the only shortest path between its ends, their crossing is
closer to their midpoints than every other crossing of both geodesics.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The detour does not follow the segment -/

/-- After the arc `w` the latitude of the detour turns back, and a curve that follows the segment
cannot do this if the segment has the same direction at `w`. -/
lemma false_of_right {φ : ℝ → ℝ} {w a : ℝ} (hφ : Tendsto φ (𝓝[>] w) (𝓝 a))
    (hge : ∀ᶠ t in 𝓝[>] w, a ≤ φ t) (hs : ∀ᶠ t in 𝓝[>] w, sin (φ t) = sin (2 * w - t))
    (hsin : sin a = sin w) (hcos : 0 < cos a * cos w) : False := by
  have h1 : Tendsto (fun t => cos ((φ t + a) / 2) * cos w) (𝓝[>] w) (𝓝 (cos a * cos w)) := by
    have : Tendsto (fun t => (φ t + a) / 2) (𝓝[>] w) (𝓝 a) := by
      have := (hφ.add_const a).div_const 2
      simpa using this
    exact ((continuous_cos.tendsto a).comp this).mul_const _
  have h2 : Tendsto (fun t => cos ((3 * w - t) / 2) * cos w) (𝓝[>] w) (𝓝 (cos w * cos w)) := by
    have : Tendsto (fun t : ℝ => (3 * w - t) / 2) (𝓝[>] w) (𝓝 w) := by
      have h : Continuous fun t : ℝ => (3 * w - t) / 2 := by fun_prop
      have := (h.tendsto w).mono_left (nhdsWithin_le_nhds (s := Ioi w))
      rwa [show (3 * w - w) / 2 = w by ring] at this
    exact ((continuous_cos.tendsto w).comp this).mul_const _
  have hww : 0 < cos w * cos w := by
    have : cos w ≠ 0 := by rintro h; rw [h, mul_zero] at hcos; exact lt_irrefl _ hcos
    exact mul_self_pos.2 this
  have h3 := h1.eventually (lt_mem_nhds hcos)
  have h4 := h2.eventually (lt_mem_nhds hww)
  have h5 := hφ.eventually (gt_mem_nhds (show a < a + 1 by linarith))
  have h6 : ∀ᶠ t in 𝓝[>] w, t < w + 1 :=
    (nhdsWithin_le_nhds) (gt_mem_nhds (show w < w + 1 by linarith))
  have h7 : ∀ᶠ t in 𝓝[>] w, w < t := self_mem_nhdsWithin
  obtain ⟨t, ht⟩ := (hge.and (hs.and (h3.and (h4.and (h5.and (h6.and h7)))))).exists
  obtain ⟨a1, a2, a3, a4, a5, a6, a7⟩ := ht
  have e1 : sin (φ t) - sin a = 2 * sin ((φ t - a) / 2) * cos ((φ t + a) / 2) := sin_sub_sin _ _
  have e2 : sin (2 * w - t) - sin w = 2 * sin ((2 * w - t - w) / 2) * cos ((2 * w - t + w) / 2) :=
    sin_sub_sin _ _
  have p1 : 0 ≤ sin ((φ t - a) / 2) :=
    sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [two_le_pi])
  have p2 : 0 < sin ((t - w) / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [two_le_pi])
  rw [show (2 * w - t - w) / 2 = -((t - w) / 2) by ring, sin_neg,
    show (2 * w - t + w) / 2 = (3 * w - t) / 2 by ring] at e2
  have e3 : 2 * sin ((φ t - a) / 2) * (cos ((φ t + a) / 2) * cos w) =
      -(2 * sin ((t - w) / 2) * (cos ((3 * w - t) / 2) * cos w)) := by
    linear_combination cos w * (e2 - e1 + a2 - hsin)
  nlinarith [mul_nonneg p1 a3.le, mul_pos p2 a4]

/-- Before the arc `w` the detour is the segment itself. A curve that follows the segment and has
the opposite direction at `w` would move back. -/
lemma false_of_left {φ : ℝ → ℝ} {w a : ℝ} (hφ : Tendsto φ (𝓝[<] w) (𝓝 a))
    (hle : ∀ᶠ t in 𝓝[<] w, φ t ≤ a) (hs : ∀ᶠ t in 𝓝[<] w, sin (φ t) = sin t)
    (hsin : sin a = sin w) (hcos : cos a * cos w < 0) : False := by
  have h1 : Tendsto (fun t => cos ((φ t + a) / 2) * cos w) (𝓝[<] w) (𝓝 (cos a * cos w)) := by
    have : Tendsto (fun t => (φ t + a) / 2) (𝓝[<] w) (𝓝 a) := by
      have := (hφ.add_const a).div_const 2
      simpa using this
    exact ((continuous_cos.tendsto a).comp this).mul_const _
  have h2 : Tendsto (fun t => cos ((t + w) / 2) * cos w) (𝓝[<] w) (𝓝 (cos w * cos w)) := by
    have : Tendsto (fun t : ℝ => (t + w) / 2) (𝓝[<] w) (𝓝 w) := by
      have h : Continuous fun t : ℝ => (t + w) / 2 := by fun_prop
      have := (h.tendsto w).mono_left (nhdsWithin_le_nhds (s := Iio w))
      rwa [show (w + w) / 2 = w by ring] at this
    exact ((continuous_cos.tendsto w).comp this).mul_const _
  have hww : 0 < cos w * cos w := by
    have : cos w ≠ 0 := by rintro h; rw [h, mul_zero] at hcos; exact lt_irrefl _ hcos
    exact mul_self_pos.2 this
  have h3 := h1.eventually (gt_mem_nhds hcos)
  have h4 := h2.eventually (lt_mem_nhds hww)
  have h5 := hφ.eventually (lt_mem_nhds (show a - 1 < a by linarith))
  have h6 : ∀ᶠ t in 𝓝[<] w, w - 1 < t :=
    (nhdsWithin_le_nhds) (lt_mem_nhds (show w - 1 < w by linarith))
  have h7 : ∀ᶠ t in 𝓝[<] w, t < w := self_mem_nhdsWithin
  obtain ⟨t, ht⟩ := (hle.and (hs.and (h3.and (h4.and (h5.and (h6.and h7)))))).exists
  obtain ⟨a1, a2, a3, a4, a5, a6, a7⟩ := ht
  have e1 : sin (φ t) - sin a = 2 * sin ((φ t - a) / 2) * cos ((φ t + a) / 2) := sin_sub_sin _ _
  have e2 : sin t - sin w = 2 * sin ((t - w) / 2) * cos ((t + w) / 2) := sin_sub_sin _ _
  have p1 : 0 ≤ sin ((a - φ t) / 2) :=
    sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith [two_le_pi])
  have p2 : 0 < sin ((w - t) / 2) := sin_pos_of_pos_of_lt_pi (by linarith) (by linarith [two_le_pi])
  rw [show (φ t - a) / 2 = -((a - φ t) / 2) by ring, sin_neg] at e1
  rw [show (t - w) / 2 = -((w - t) / 2) by ring, sin_neg] at e2
  have e3 : 2 * sin ((a - φ t) / 2) * (cos ((φ t + a) / 2) * cos w) =
      2 * sin ((w - t) / 2) * (cos ((t + w) / 2) * cos w) := by
    linear_combination cos w * (e1 - e2 - a2 + hsin)
  nlinarith [mul_nonneg p1 (neg_nonneg.2 a3.le), mul_pos p2 a4]

/-- If a segment contains half a revolution that begins neither at a vertex nor at a pole, it is
not the only shortest path between its ends. -/
lemma not_onlyShortest {f : ℝ} {g : Geodesic} {u v w : ℝ} (hf : f < 1) (hC : 0 < g.C)
    (hu : u ≤ w) (hv : w + π ≤ v) (hw : cos w ≠ 0) : ¬ OnlyShortest f g u v := by
  intro hshort
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have hd : 0 < dd g.C w := by
    rw [dd_eq' g.circle]
    have := sq_pos_of_ne_zero hw
    positivity
  obtain ⟨a, b, hab, h2, h1⟩ := exists_flip (x := g.point f w) (y := g.point f (w + π))
    (by rw [radius_sq]; exact hd) (by rw [radius_sq, radius_sq, dd_add_pi])
    (by simp only [Geodesic.point_two, sin_add_pi]; ring)
  have huv : u ≤ v := by linarith [pi_pos]
  have hpath : IsPath f (detour f g a b w) u v (g.point f u) (g.point f v) :=
    ⟨huv, (continuous_detour hab h1 h2).continuousOn, fun t _ => detour_mem hf hab t,
      if_pos hu, detour_late h2 hv⟩
  have hlen := eVariationOn_detour (f := f) (g := g) hab h1 h2 hu hv
  refine absurd (hshort _ u v hpath ?_) (by rw [hlen]; exact lt_irrefl _)
  rintro ⟨φ, hc, hm, hφu, -, hφ⟩
  -- Equal points have equal latitudes
  have height : ∀ {x y : ℝ}, (1 - f) * (g.C * sin x) = (1 - f) * (g.C * sin y) → sin x = sin y :=
    fun h => mul_left_cancel₀ hC.ne' (mul_left_cancel₀ h1f h)
  have hwm : w ∈ Icc u v := ⟨hu, by linarith [pi_pos]⟩
  have hwv : w < v := by linarith [pi_pos]
  have hsin : sin (φ w) = sin w := by
    have h := congrFun (congrArg (·.ofLp) (hφ w hwm)) 2
    rw [detour_early le_rfl] at h
    exact (height h).symm
  have hcos2 : cos (φ w) ^ 2 = cos w ^ 2 := by
    have e1 := sin_sq_add_cos_sq (φ w)
    have e2 := sin_sq_add_cos_sq w
    rw [hsin] at e1
    linarith
  have hprod : cos (φ w) * cos w ≠ 0 := by
    refine mul_ne_zero (fun h => hw ?_) hw
    rw [h] at hcos2
    exact pow_eq_zero_iff two_ne_zero |>.1 (by simpa using hcos2.symm)
  have hcw : ContinuousWithinAt φ (Icc u v) w := hc w hwm
  -- The curve to the right of `w`
  have right : 0 < cos (φ w) * cos w → False := fun h => by
    have hn : Icc u v ∈ 𝓝[>] w := Icc_mem_nhdsGT_of_mem ⟨hu, hwv⟩
    have hn2 : Ioc w (w + π) ∈ 𝓝[>] w := Ioc_mem_nhdsGT (by linarith [pi_pos])
    refine false_of_right (hcw.mono_left (nhdsWithin_le_of_mem hn)) ?_ ?_ hsin h
    · filter_upwards [hn, hn2] with t ht ht2
      exact hm hwm ht ht2.1.le
    · filter_upwards [hn, hn2] with t ht ht2
      have h3 := congrFun (congrArg (·.ofLp) (hφ t ht)) 2
      rw [detour_mid h1 ht2.1.le ht2.2] at h3
      simp only [flip_two, Geodesic.point_two] at h3
      refine height ?_
      rw [← h3, show 2 * w + π - t = (2 * w - t) + π by ring, sin_add_pi]; ring
  rcases lt_or_gt_of_ne hprod with h | h
  · -- The segment begins before `w`, because `φ u = u`
    have huw : u < w := by
      refine hu.lt_of_ne fun h0 => ?_
      subst h0
      rw [hφu] at h
      exact absurd h (not_lt.2 (mul_self_nonneg _))
    have hn : Icc u v ∈ 𝓝[<] w := Icc_mem_nhdsLT_of_mem ⟨huw, hwv.le⟩
    refine false_of_left (hcw.mono_left (nhdsWithin_le_of_mem hn)) ?_ ?_ hsin h
    · filter_upwards [hn, self_mem_nhdsWithin] with t ht ht2
      exact hm ht hwm (le_of_lt ht2)
    · filter_upwards [hn, self_mem_nhdsWithin] with t ht ht2
      have h3 := congrFun (congrArg (·.ofLp) (hφ t ht)) 2
      rw [detour_early (le_of_lt ht2)] at h3
      exact (height h3).symm
  · exact right h

/-! ### Meridians from pole to pole -/

/-- The rotation around the polar axis by a quarter of a turn. -/
noncomputable def quarter (x : Space) : Space := !₂[-x 1, x 0, x 2]

@[simp] lemma quarter_zero (x : Space) : quarter x 0 = -x 1 := rfl
@[simp] lemma quarter_one (x : Space) : quarter x 1 = x 0 := rfl
@[simp] lemma quarter_two (x : Space) : quarter x 2 = x 2 := rfl

lemma quarter_isometry : Isometry quarter :=
  isometry_of_sq fun x y => by simp only [quarter_zero, quarter_one, quarter_two]; ring

/-- A meridian from pole to pole is not the only shortest path between the poles. -/
lemma not_onlyShortest_of_pole {f : ℝ} {g : Geodesic} {u : ℝ} (hf : f < 1) (hS : g.S = 0)
    (hu : cos u = 0) : ¬ OnlyShortest f g u (u + π) := by
  intro hshort
  have hpole : ∀ {x}, cos x = 0 → quarter (g.point f x) = g.point f x := by
    intro x hx
    ext i
    fin_cases i <;> simp [hS, hx]
  have hu' : cos (u + π) = 0 := by rw [cos_add_pi, hu, neg_zero]
  have hpath : IsPath f (quarter ∘ g.point f) u (u + π) (g.point f u) (g.point f (u + π)) := by
    refine ⟨by linarith [pi_pos],
      (quarter_isometry.continuous.comp (continuous_point g f)).continuousOn, fun t _ => ?_,
      hpole hu, hpole hu'⟩
    have := g.point_mem hf t
    simp only [ellipsoid, mem_ofPred_eq, Function.comp_apply, quarter_zero, quarter_one,
      quarter_two] at *
    linarith
  refine absurd (hshort _ _ _ hpath ?_) (by
    rw [eVariationOn_isometry quarter_isometry]; exact lt_irrefl _)
  rintro ⟨φ, -, -, -, -, hφ⟩
  -- On the equator both curves are perpendicular
  have h := hφ (u + π / 2) ⟨by linarith [pi_pos], by linarith [pi_pos]⟩
  have h0 := congrFun (congrArg (·.ofLp) h) 0
  have h1 := congrFun (congrArg (·.ofLp) h) 1
  simp only [Function.comp_apply, quarter_zero, quarter_one, Geodesic.point_zero,
    Geodesic.point_one, Geodesic.angle, hS, mul_zero, zero_mul, sub_zero, add_zero,
    cos_add_pi_div_two] at h0 h1
  have h2 := sin_sq_add_cos_sq g.node
  have h3 := sin_sq_add_cos_sq u
  rw [hu] at h3
  have h4 : sin u = 0 := by
    linear_combination (sin g.node) * h0 - (cos g.node) * h1 + (sin u) * (-h2)
  rw [h4] at h3; norm_num at h3

/-- What it means for a segment to be the only shortest path: it covers at most half a revolution,
and exactly half a revolution only if it begins at a vertex. -/
structure Short (g : Geodesic) (u v : ℝ) : Prop where
  le : v ≤ u + π
  vertex : v = u + π → 0 < g.S ∧ g.C * cos u = 0

/-- A segment that is the only shortest path between its ends covers at most half a revolution. -/
theorem OnlyShortest.short {f : ℝ} {g : Geodesic} {u v : ℝ} (h₀ : 0 ≤ f) (hf : f < 1)
    (h : OnlyShortest f g u v) : Short g u v := by
  rcases g.C_nonneg.eq_or_lt with hC | hC
  · -- The equator
    refine ⟨not_lt.1 fun hlt => not_onlyShortest_of_equator h₀ hf hC.symm hlt h, fun _ => ?_⟩
    rw [S_of_equator hC.symm, ← hC]
    exact ⟨one_pos, zero_mul _⟩
  constructor
  · by_contra hlt
    push Not at hlt
    -- A place close to `u` that is not a vertex
    obtain ⟨w, h1, h2, h3⟩ : ∃ w, u ≤ w ∧ w + π ≤ v ∧ cos w ≠ 0 := by
      by_cases h0 : cos u = 0
      · refine ⟨u + min 1 (v - u - π), ?_, ?_, ?_⟩
        · linarith [lt_min one_pos (by linarith : 0 < v - u - π)]
        · linarith [min_le_right 1 (v - u - π)]
        · have hs : sin u ≠ 0 := by
            intro hs
            have := sin_sq_add_cos_sq u
            rw [h0, hs] at this; norm_num at this
          have hp : 0 < min 1 (v - u - π) := lt_min one_pos (by linarith)
          have hp' : min 1 (v - u - π) < π :=
            (min_le_left _ _).trans_lt (by linarith [two_le_pi])
          rw [cos_add, h0, zero_mul, zero_sub, neg_ne_zero]
          exact mul_ne_zero hs (sin_pos_of_pos_of_lt_pi hp hp').ne'
      · exact ⟨u, le_rfl, hlt.le, h0⟩
    exact not_onlyShortest hf hC h1 h2 h3 h
  · rintro rfl
    have h0 : cos u = 0 := by
      by_contra h0
      exact not_onlyShortest hf hC le_rfl le_rfl h0 h
    refine ⟨g.S_nonneg.lt_of_ne fun hS => ?_, by rw [h0, mul_zero]⟩
    exact not_onlyShortest_of_pole hf hS.symm h0 h

/-! ### The conjecture -/

/-- The distance of the arc `r` from the midpoint of the segment between the arcs `u` and `v`. -/
noncomputable def Geodesic.fromMidpoint (g : Geodesic) (f u v r : ℝ) : ℝ :=
  |g.length f r - (g.length f u + g.length f v) / 2|

/-- One segment: `x` is the length from the crossing to the other one, and `m` is twice the way from
the crossing to the midpoint. -/
lemma midpoint_gain {g : Geodesic} {f u v q r : ℝ} (hf : f < 1) (h : Short g u v)
    (hq : q ∈ Icc u v) : ∃ m : ℝ, |g.length f r - g.length f q| - m ≤
        g.fromMidpoint f u v r - g.fromMidpoint f u v q ∧ m ≤ g.halfLength f ∧
      (m = g.halfLength f → 0 < g.S ∧ g.C * cos q = 0) := by
  have mono := strictMono_len (e := ecc f) g.circle (ecc_lt_one hf)
  have hu := mono.monotone hq.1
  have hv := mono.monotone hq.2
  have hπ : len (ecc f) g.C (u + π) = half (ecc f) g.C + len (ecc f) g.C u := by
    have := len_shift (e := ecc f) (C := g.C) 1 u
    push_cast at this
    rw [show u + π = 1 * π + u by ring, this]; ring
  have hle := mono.monotone h.le
  rw [hπ] at hle
  unfold Geodesic.fromMidpoint Geodesic.length Geodesic.halfLength
  set L := len (ecc f) g.C
  refine ⟨|(L u - L q) + (L v - L q)|, ?_, ?_, ?_⟩
  · have h1 : L r - (L u + L v) / 2 = (L r - L q) - ((L u - L q) + (L v - L q)) / 2 := by ring
    have h2 : L q - (L u + L v) / 2 = -(((L u - L q) + (L v - L q)) / 2) := by ring
    rw [h1, h2, abs_neg, abs_div, abs_two]
    have := abs_sub_abs_le_abs_sub (L r - L q) (((L u - L q) + (L v - L q)) / 2)
    rw [abs_div, abs_two] at this
    linarith
  · rw [abs_le]; constructor <;> linarith
  · intro heq
    -- The crossing is an end of a segment of half a revolution
    have hends : (L u = L q ∨ L v = L q) ∧ L v = half (ecc f) g.C + L u := by
      rcases abs_cases ((L u - L q) + (L v - L q)) with ⟨h1, _⟩ | ⟨h1, _⟩
      · exact ⟨Or.inl (by linarith), by linarith⟩
      · exact ⟨Or.inr (by linarith), by linarith⟩
    have hvu : v = u + π := mono.injective (by rw [hπ]; exact hends.2)
    obtain ⟨hS, hc⟩ := h.vertex hvu
    refine ⟨hS, ?_⟩
    rcases hends.1 with h1 | h1
    · rw [← mono.injective h1]; exact hc
    · rw [← mono.injective h1, hvu, cos_add_pi]; linarith

/-- The conjecture for segments of at most half a revolution. -/
theorem karney_of_short {g₁ g₂ : Geodesic} {f : ℝ} (h₀ : 0 ≤ f) (hf : f < 1)
    (hne : g₁.track f ≠ g₂.track f) {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ}
    (s₁ : Short g₁ u₁ v₁) (s₂ : Short g₂ u₂ v₂) (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂)
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ := by
  obtain ⟨m₁, a1, b1, c1⟩ := midpoint_gain (r := r₁) hf s₁ hq₁
  obtain ⟨m₂, a2, b2, c2⟩ := midpoint_gain (r := r₂) hf s₂ hq₂
  have hd := distance h₀ hf hne hQ hR hQR
  by_contra hle
  push Not at hle
  obtain ⟨hS1, hc1⟩ := c1 (by linarith)
  obtain ⟨hS2, hc2⟩ := c2 (by linarith)
  -- The crossing is a vertex of both geodesics, so they are the same
  obtain ⟨_, _, hz⟩ := (point_eq_iff hf).1 hQ
  have hdd : dd g₁.C q₁ = dd g₂.C q₂ := by unfold dd; rw [hz]
  rw [dd_eq g₁.circle, dd_eq g₂.circle, hc1, hc2] at hdd
  have hS : g₁.S = g₂.S := (sq_eq_sq₀ hS1.le hS2.le).1 (by linarith)
  have hC := C_eq hS
  rcases g₁.C_nonneg.eq_or_lt with h0 | hpos
  · exact hne (track_of_equator hf h0.symm (hC ▸ h0.symm))
  · have hcos1 : cos q₁ = 0 := by
      rcases mul_eq_zero.1 hc1 with h | h
      · exact absurd h hpos.ne'
      · exact h
    obtain ⟨j, hj⟩ := mirror_of_eq hf hS hne hpos hQ (dd_pos g₁.circle hS1)
    obtain ⟨i, hi⟩ := cos_eq_zero_iff.1 hcos1
    refine hne (track_eq_of_shift (q := q₁) (j := j - i) hf hS (dd_pos g₁.circle hS1) ?_)
    rw [hQ, hj]; congr 1; push_cast; rw [hi]; ring

/-- **Karney's conjecture for oblate ellipsoids and the sphere.** Let two segments of different
geodesics meet in the arcs `q₁` and `q₂`, and let each of them be the only shortest path between its
ends. Then this crossing is closer to the midpoints of the segments than every other crossing of both
geodesics. -/
theorem karney {g₁ g₂ : Geodesic} {f : ℝ} (h₀ : 0 ≤ f) (hf : f < 1)
    (hne : g₁.track f ≠ g₂.track f) {u₁ v₁ u₂ v₂ q₁ q₂ r₁ r₂ : ℝ}
    (s₁ : OnlyShortest f g₁ u₁ v₁) (s₂ : OnlyShortest f g₂ u₂ v₂)
    (hq₁ : q₁ ∈ Icc u₁ v₁) (hq₂ : q₂ ∈ Icc u₂ v₂)
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.fromMidpoint f u₁ v₁ q₁ + g₂.fromMidpoint f u₂ v₂ q₂ <
      g₁.fromMidpoint f u₁ v₁ r₁ + g₂.fromMidpoint f u₂ v₂ r₂ :=
  karney_of_short h₀ hf hne (s₁.short h₀ hf) (s₂.short h₀ hf) hq₁ hq₂ hQ hR hQR

end Crossings
