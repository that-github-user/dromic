import Crossings.Arcs

/-!
# A shortest path between any two points

Two points of a prolate ellipsoid are joined by an arc of a geodesic that is a shortest path. The
constant of Clairaut of this geodesic is found with the intermediate value theorem.
-/

open Real Set Filter Topology

namespace Crossings

variable {e f : ℝ}

/-! ### Continuity in the constant of Clairaut -/

/-- The rate of the longitude with the constant `par a`. -/
noncomputable def famLon (e a t : ℝ) : ℝ := par a * √(1 - e * famD a t) / famD a t

lemma continuous_famLon : Continuous fun p : ℝ × ℝ => famLon e p.1 p.2 := by
  unfold famLon
  exact ((continuous_par.comp continuous_fst).mul
    (continuous_const.sub (continuous_const.mul continuous_famD)).sqrt).div continuous_famD
      fun _ => (famD_pos _ _).ne'

lemma lon_eq_fam {S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 < S) (hS1 : S < 1) (σ : ℝ) :
    lon e S C σ = ∫ t in (0 : ℝ)..σ, famLon e (parOf S) t := by
  unfold lon
  refine intervalIntegral.integral_congr fun t _ => ?_
  unfold famLon ww
  rw [famD_parOf h hS hS1, par_parOf hS hS1]

lemma continuousOn_arcOf (β : ℝ) : ContinuousOn (fun S => arcOf S β) (Ioo 0 1) := by
  unfold arcOf
  refine continuous_arcsin.comp_continuousOn (continuousOn_const.div
    continuous_northOf.continuousOn fun S hS => (northOf_pos hS.1.le hS.2).ne')

lemma continuousOn_lon_arcOf (β : ℝ) :
    ContinuousOn (fun S => lon e S (northOf S) (arcOf S β)) (Ioo 0 1) := by
  have h1 : Continuous fun p : ℝ × ℝ => ∫ t in (0 : ℝ)..p.2, famLon e p.1 t := by
    refine intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
      (f := fun (p : ℝ × ℝ) t => famLon e p.1 t) ?_ continuous_snd
    exact continuous_famLon.comp ((continuous_fst.comp continuous_fst).prodMk continuous_snd)
  have h2 : ContinuousOn (fun S => (parOf S, arcOf S β)) (Ioo 0 1) :=
    ContinuousOn.prodMk (fun S hS => (hasDerivAt_parOf hS.1 hS.2).continuousAt.continuousWithinAt)
      (continuousOn_arcOf β)
  refine (h1.comp_continuousOn h2).congr fun S hS => ?_
  exact lon_eq_fam (northOf_sq hS.1.le hS.2.le) hS.1 hS.2 _

lemma continuousOn_over (β γ : ℝ) : ContinuousOn (fun S => over e S β γ) (Ioo 0 1) :=
  (continuous_turn.continuousOn.sub (continuousOn_lon_arcOf β)).sub (continuousOn_lon_arcOf γ)

/-- For a small constant of Clairaut the longitude up to a latitude is small. -/
lemma abs_lon_arcOf_le {S β : ℝ} (h0 : 0 < S) (h1 : S < 1) (hβ : S ≤ cos β) :
    |lon e S (northOf S) (arcOf S β)| ≤ S * (√(1 + |e|) / cos β ^ 2 * (π / 2)) := by
  have hcirc := northOf_sq h0.le h1.le
  have hcβ : 0 < cos β := h0.trans_le hβ
  have hσ : |arcOf S β| ≤ π / 2 := abs_le.2 (arcsin_mem_Icc _)
  have h2 := intervalIntegral.norm_integral_le_of_norm_le_const (a := 0) (b := arcOf S β)
    (f := fun t => S * ww e (northOf S) t / dd (northOf S) t) (C := S * √(1 + |e|) / cos β ^ 2)
    fun t ht => by
      have hD := dd_pos (σ := t) hcirc h0
      have hw := ww_nonneg (e := e) (C := northOf S) (σ := t)
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      have h3 : cos β ^ 2 ≤ dd (northOf S) t := by
        have h4 : |sin t| ≤ |sin (arcOf S β)| := by
          have hm := abs_le.1 hσ
          rcases le_total 0 (arcOf S β) with h5 | h5
          · rw [uIoc_of_le h5] at ht
            rw [abs_of_nonneg (sin_nonneg_of_nonneg_of_le_pi ht.1.le (by linarith [pi_pos, ht.2])),
              abs_of_nonneg (sin_nonneg_of_nonneg_of_le_pi h5 (by linarith [pi_pos]))]
            exact sin_le_sin_of_le_of_le_pi_div_two (by linarith [ht.1]) hm.2 ht.2
          · rw [uIoc_of_ge h5] at ht
            rw [abs_of_nonpos (sin_nonpos_of_nonpos_of_neg_pi_le ht.2 (by linarith [pi_pos, ht.1])),
              abs_of_nonpos (sin_nonpos_of_nonpos_of_neg_pi_le h5 (by linarith [pi_pos]))]
            have := sin_le_sin_of_le_of_le_pi_div_two hm.1 (by linarith [ht.2, pi_pos]) ht.1.le
            linarith
        have h5 := sin_arcOf h0.le h1 hβ
        have h6 : (northOf S * sin t) ^ 2 ≤ sin β ^ 2 := by
          rw [← h5, mul_pow, mul_pow]
          exact mul_le_mul_of_nonneg_left (sq_le_sq.2 h4) (sq_nonneg _)
        unfold dd
        linarith [sin_sq_add_cos_sq β]
      have h4 : ww e (northOf S) t ≤ √(1 + |e|) := by
        have h5 := mul_le_mul_of_nonneg_right (neg_le_abs e) hD.le
        have h6 := mul_le_mul_of_nonneg_left (dd_le_one (C := northOf S) (σ := t)) (abs_nonneg e)
        unfold ww; exact sqrt_le_sqrt (by linarith)
      exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left h4 h0.le) (by positivity) h3
  rw [Real.norm_eq_abs, sub_zero] at h2
  refine h2.trans ?_
  have h3 : 0 ≤ S * √(1 + |e|) / cos β ^ 2 := by positivity
  calc _ ≤ S * √(1 + |e|) / cos β ^ 2 * (π / 2) := mul_le_mul_of_nonneg_left hσ h3
    _ = _ := by ring

/-! ### Geodesics through given points -/

/-- The point with the reduced latitude `β` and the longitude `l`. -/
noncomputable def pt (f β l : ℝ) : Space := !₂[cos β * cos l, cos β * sin l, (1 - f) * sin β]

/-- A pair of points is joined by a shortest arc. -/
def HasArc (f : ℝ) (x y : Space) : Prop :=
  ∃ (g : Geodesic) (u v : ℝ), u ≤ v ∧ ((g.point f u = x ∧ g.point f v = y) ∨
    (g.point f u = y ∧ g.point f v = x)) ∧ ∀ l, Linked f x y l → g.length f v - g.length f u ≤ l

lemma HasArc.symm {x y : Space} (h : HasArc f x y) : HasArc f y x := by
  obtain ⟨g, u, v, huv, hp, hl⟩ := h
  exact ⟨g, u, v, huv, hp.symm, fun l h => hl l h.symm⟩

lemma point_eq_pt (hf : f < 1) (g : Geodesic) (hS : 0 < g.S) {σ β l : ℝ} (hβ : 0 ≤ cos β)
    (h1 : g.C * sin σ = sin β) (h2 : g.node + lon (ecc f) g.S g.C σ = l) :
    g.point f σ = pt f β l := by
  obtain ⟨p0, p1⟩ := polar' g.circle hS (ecc_lt_one hf) g.node σ
  have h3 : √(dd g.C σ) = cos β := by
    unfold dd; rw [h1, show 1 - sin β ^ 2 = cos β ^ 2 by linarith [sin_sq_add_cos_sq β], sqrt_sq hβ]
  rw [h2, h3] at p0 p1
  ext i
  fin_cases i
  · exact p0
  · exact p1
  · change (1 - f) * (g.C * sin σ) = (1 - f) * sin β; rw [h1]

lemma meridian_eq_pt (g : Geodesic) (hS : g.S = 0) (σ : ℝ) : g.point f σ = pt f σ g.node := by
  have hC := C_of_meridian hS
  ext i
  fin_cases i
  · change cos σ * cos (g.angle f σ) - g.S * sin σ * sin (g.angle f σ) = cos σ * cos g.node
    simp [Geodesic.angle, hS]
  · change cos σ * sin (g.angle f σ) + g.S * sin σ * cos (g.angle f σ) = cos σ * sin g.node
    simp [Geodesic.angle, hS]
  · change (1 - f) * (g.C * sin σ) = (1 - f) * sin σ; rw [hC, one_mul]

/-- The meridian with the longitude `l`. -/
noncomputable def meridian (l : ℝ) : Geodesic := ⟨0, l, le_rfl, by positivity⟩

lemma meridian_S (l : ℝ) : (meridian l).S = 0 := sin_zero

/-- Two points on the same side of the axis. -/
lemma hasArc_of_meridian (hf : f ≤ 0) {β γ : ℝ} (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) (l : ℝ) : HasArc f (pt f β l) (pt f γ l) := by
  have key : ∀ {β γ : ℝ}, β ∈ Icc (-(π / 2)) (π / 2) → γ ∈ Icc (-(π / 2)) (π / 2) → β ≤ γ →
      HasArc f (pt f β l) (pt f γ l) := fun {β γ} hβ hγ h => by
    have hp : ∀ σ, (meridian l).point f σ = pt f σ l := fun σ => meridian_eq_pt _ (meridian_S l) σ
    refine ⟨meridian l, β, γ, h, Or.inl ⟨hp β, hp γ⟩, fun L hL => ?_⟩
    have := meridian_direct (f := f) (g := meridian l) (by linarith) (meridian_S l) 0 hβ hγ (l := L) (by
      simp only [Int.cast_zero, zero_mul, zero_add, hp]; exact hL)
    simp only [Int.cast_zero, zero_mul, zero_add] at this
    exact (le_abs_self _).trans this
  rcases le_total β γ with h | h
  · exact key hβ hγ h
  · exact (key hγ hβ h).symm

/-- The geodesic with the constant of Clairaut `S`. -/
noncomputable def withConstant (S ν : ℝ) (h : 0 ≤ S) : Geodesic :=
  ⟨arcsin S, ν, arcsin_nonneg.2 h, arcsin_le_pi_div_two _⟩

lemma withConstant_S {S ν : ℝ} (h : 0 ≤ S) (h1 : S ≤ 1) : (withConstant S ν h).S = S :=
  sin_arcsin (by linarith) h1

lemma withConstant_C {S ν : ℝ} (h : 0 ≤ S) : (withConstant S ν h).C = northOf S := cos_arcsin S

/-- An arc with the right latitudes and the right longitude joins two points. -/
lemma hasArc_of_constant (hf : f ≤ 0) {S β γ l Λ u v : ℝ} (hS : 0 < S) (hS1 : S < 1)
    (hβ : 0 ≤ cos β) (hγ : 0 ≤ cos γ) (huv : u ≤ v) (hu : northOf S * sin u = sin β)
    (hv : northOf S * sin v = sin γ)
    (hΛ : lon (ecc f) S (northOf S) v - lon (ecc f) S (northOf S) u = Λ) (hπ : Λ ≤ π) :
    HasArc f (pt f β l) (pt f γ (l + Λ)) := by
  have hf1 : f < 1 := by linarith
  set g := withConstant S (l - lon (ecc f) S (northOf S) u) hS.le with hg
  have gS : g.S = S := withConstant_S hS.le hS1.le
  have gC : g.C = northOf S := withConstant_C hS.le
  have gν : g.node = l - lon (ecc f) S (northOf S) u := rfl
  have pu : g.point f u = pt f β l :=
    point_eq_pt hf1 g (by rw [gS]; exact hS) hβ (by rw [gC]; exact hu) (by rw [gS, gC, gν]; ring)
  have pv : g.point f v = pt f γ (l + Λ) :=
    point_eq_pt hf1 g (by rw [gS]; exact hS) hγ (by rw [gC]; exact hv)
      (by rw [gS, gC, gν, ← hΛ]; ring)
  refine ⟨g, u, v, huv, Or.inl ⟨pu, pv⟩, fun L hL => ?_⟩
  refine shortest_of_lon hf g (by rw [gS]; exact hS) huv (by rw [gS, gC, hΛ]; exact hπ) ?_
  rw [pu, pv]; exact hL

/-- A geodesic without a vertex between both points. -/
lemma hasArc_direct (hf : f ≤ 0) {S β γ l Λ : ℝ} (hS : 0 < S) (hS1 : S < 1) (hβ : S ≤ cos β)
    (hγ : S ≤ cos γ) (hπ : Λ ≤ π)
    (hΛ : |lon (ecc f) S (northOf S) (arcOf S β) - lon (ecc f) S (northOf S) (arcOf S γ)| = Λ) :
    HasArc f (pt f β l) (pt f γ (l + Λ)) := by
  have he' : ecc f < 1 := ecc_lt_one (by linarith)
  have hcirc := northOf_sq hS.le hS1.le
  have hmono := strictMono_lon (e := ecc f) he' hcirc hS
  have sβ := sin_arcOf hS.le hS1 hβ
  have sγ := sin_arcOf hS.le hS1 hγ
  rcases le_total (arcOf S β) (arcOf S γ) with h | h
  · rw [abs_sub_comm, abs_of_nonneg (by linarith [hmono.monotone h])] at hΛ
    exact hasArc_of_constant hf hS hS1 (hS.le.trans hβ) (hS.le.trans hγ) h sβ sγ hΛ hπ
  · rw [abs_of_nonneg (by linarith [hmono.monotone h])] at hΛ
    refine hasArc_of_constant hf hS hS1 (hS.le.trans hβ) (hS.le.trans hγ)
      (u := π - arcOf S β) (v := π - arcOf S γ) (by linarith) (by rw [sin_pi_sub]; exact sβ)
      (by rw [sin_pi_sub]; exact sγ) ?_ hπ
    have h1 := lon_mirror (e := ecc f) hcirc hS.le 1 (arcOf S β)
    have h2 := lon_mirror (e := ecc f) hcirc hS.le 1 (arcOf S γ)
    push_cast at h1 h2
    rw [one_mul, one_mul] at h1 h2
    rw [h1, h2, ← hΛ]; ring

/-- The two sides of the equator. -/
def Sides (k : ℤ) (β γ β' γ' : ℝ) : Prop :=
  (k = 0 ∧ β' = β ∧ γ' = γ) ∨ (k = 1 ∧ β' = -β ∧ γ' = -γ)

lemma Sides.cos_eq {k : ℤ} {β γ β' γ' : ℝ} (h : Sides k β γ β' γ') :
    cos β' = cos β ∧ cos γ' = cos γ := by
  rcases h with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩ <;> simp

lemma Sides.sin_eq {k : ℤ} {β γ β' γ' : ℝ} (h : Sides k β γ β' γ') {C x : ℝ} :
    (C * sin x = sin β' → C * sin (k * π + x) = sin β) ∧
      (C * sin x = sin γ' → C * sin (k * π + x) = sin γ) := by
  rcases h with ⟨rfl, rfl, rfl⟩ | ⟨rfl, rfl, rfl⟩
  · simp
  · simp only [Int.cast_one, one_mul, add_comm π x, sin_add_pi, sin_neg, mul_neg]
    exact ⟨fun h => by rw [h, neg_neg], fun h => by rw [h, neg_neg]⟩

/-- A geodesic over a vertex. -/
lemma hasArc_over (hf : f ≤ 0) {S β γ β' γ' l Λ : ℝ} {k : ℤ} (hk : Sides k β γ β' γ') (hS : 0 < S)
    (hS1 : S < 1) (hβ : S ≤ cos β) (hγ : S ≤ cos γ) (hπ : Λ ≤ π) (hΛ : over (ecc f) S β' γ' = Λ) :
    HasArc f (pt f β l) (pt f γ (l + Λ)) := by
  have he' : ecc f < 1 := ecc_lt_one (by linarith)
  have hcirc := northOf_sq hS.le hS1.le
  obtain ⟨cβ, cγ⟩ := hk.cos_eq
  have sβ := sin_arcOf (β := β') hS.le hS1 (by rwa [cβ])
  have sγ := sin_arcOf (β := γ') hS.le hS1 (by rwa [cγ])
  have h1 : arcOf S β' ≤ π / 2 := arcsin_le_pi_div_two _
  have h2 : arcOf S γ' ≤ π / 2 := arcsin_le_pi_div_two _
  refine hasArc_of_constant hf hS hS1 (hS.le.trans hβ) (hS.le.trans hγ)
    (u := k * π + arcOf S β') (v := k * π + (π - arcOf S γ')) (by linarith)
    (hk.sin_eq.1 sβ) (hk.sin_eq.2 (by rw [sin_pi_sub]; exact sγ)) ?_ hπ
  have h3 := lon_mirror (e := ecc f) hcirc hS.le 1 (arcOf S γ')
  push_cast at h3
  rw [one_mul, one_mul] at h3
  rw [lon_shift hcirc hS.le, lon_shift hcirc hS.le, h3, ← hΛ]
  unfold over
  rw [turn_eq hcirc hS he']; ring

/-- The meridian over a pole. -/
lemma hasArc_pole (hf : f ≤ 0) {β γ β' γ' l : ℝ} {k : ℤ} (hk : Sides k β γ β' γ')
    (hβ : β ∈ Icc (-(π / 2)) (π / 2)) (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) (hsum : 0 ≤ β' + γ')
    (h : ∀ S, 0 < S → S < cos β → S < cos γ → over (ecc f) S β' γ' ≤ π) :
    HasArc f (pt f β l) (pt f γ (l + π)) := by
  obtain ⟨cβ, cγ⟩ := hk.cos_eq
  have hβ' : β' ∈ Icc (-(π / 2)) (π / 2) := by
    rcases hk with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact hβ
    · exact neg_mem_belt hβ
  have hγ' : γ' ∈ Icc (-(π / 2)) (π / 2) := by
    rcases hk with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
    · exact hγ
    · exact neg_mem_belt hγ
  set g := meridian (l + k * π) with hg
  have gS : g.S = 0 := meridian_S _
  have gν : g.node = l + k * π := rfl
  have pu : g.point f (k * π + β') = pt f β l := by
    rw [meridian_eq_pt g gS, gν]
    rcases hk with ⟨rfl, rfl, _⟩ | ⟨rfl, rfl, _⟩
    · simp
    · simp only [pt, Int.cast_one, one_mul, add_comm π (-β), cos_add_pi, sin_add_pi, cos_neg, sin_neg]
      ring_nf
  have pv : g.point f (k * π + (π - γ')) = pt f γ (l + π) := by
    rw [meridian_eq_pt g gS, gν]
    rcases hk with ⟨rfl, _, rfl⟩ | ⟨rfl, _, rfl⟩
    · simp only [pt, Int.cast_zero, zero_mul, zero_add, add_zero, cos_add_pi, sin_add_pi, cos_pi_sub,
        sin_pi_sub]
      ring_nf
    · simp only [pt, Int.cast_one, one_mul, show π + (π - -γ) = γ + 2 * π by ring, cos_add_two_pi,
        sin_add_two_pi]
  refine ⟨g, _, _, ?_, Or.inl ⟨pu, pv⟩, fun L hL => ?_⟩
  · linarith [hβ'.2, hγ'.2]
  · refine meridian_over (by linarith) gS k hβ' hγ' hsum (fun S h1 h2 h3 => ?_) ?_
    · exact h S h1 (by rwa [← cβ]) (by rwa [← cγ])
    · rw [pu, pv]; exact hL

/-- Two points of the equator. -/
lemma hasArc_equator (hf : f ≤ 0) {l Λ : ℝ} (h0 : 0 ≤ Λ) (hπ : Λ ≤ π) :
    HasArc f (pt f 0 l) (pt f 0 (l + Λ)) := by
  have hf1 : f < 1 := by linarith
  have hb : 0 < 1 - f := by linarith
  let g : Geodesic := ⟨π / 2, l, by positivity, le_rfl⟩
  have gS : g.S = 1 := sin_pi_div_two
  have gC : g.C = 0 := cos_pi_div_two
  have hp : ∀ x, g.point f x = pt f 0 (l + (1 - f) * x) := fun x => by
    obtain ⟨a0, a1, a2⟩ := point_of_equator hf1 gC x
    ext i
    fin_cases i
    · change g.point f x 0 = cos 0 * cos (l + (1 - f) * x); rw [a0, cos_zero, one_mul]
    · change g.point f x 1 = cos 0 * sin (l + (1 - f) * x); rw [a1, cos_zero, one_mul]
    · change g.point f x 2 = (1 - f) * sin 0; rw [a2, sin_zero, mul_zero]
  have hlon : ∀ x, lon (ecc f) g.S g.C x = (1 - f) * x := fun x => by
    unfold lon
    simp only [gS, gC, ww_of_equator hf1, show ∀ t, dd 0 t = 1 from fun t => by unfold dd; ring,
      one_mul, div_one, intervalIntegral.integral_const, smul_eq_mul, sub_zero]
    ring
  have p0 : g.point f 0 = pt f 0 l := by rw [hp, mul_zero, add_zero]
  have p1 : g.point f (Λ / (1 - f)) = pt f 0 (l + Λ) := by rw [hp]; congr 2; field_simp
  refine ⟨g, 0, Λ / (1 - f), by positivity, Or.inl ⟨p0, p1⟩, fun L hL => ?_⟩
  refine shortest_of_lon hf g (by rw [gS]; exact one_pos) (by positivity) ?_ (by rw [p0, p1]; exact hL)
  rw [hlon, hlon, mul_zero, sub_zero, mul_div_cancel₀ _ hb.ne']; exact hπ

/-- Two points on different meridians that are not poles. -/
theorem hasArc_of_lon (hf : f ≤ 0) {β γ : ℝ} (hβ : β ∈ Icc (-(π / 2)) (π / 2))
    (hγ : γ ∈ Icc (-(π / 2)) (π / 2)) (cβ : 0 < cos β) (cγ : 0 < cos γ) (l : ℝ) {Λ : ℝ} (h0 : 0 < Λ)
    (hπ : Λ ≤ π) : HasArc f (pt f β l) (pt f γ (l + Λ)) := by
  have hf1 : f < 1 := by linarith
  have he : ecc f ≤ 0 := by unfold ecc; nlinarith
  have he' : ecc f < 1 := ecc_lt_one hf1
  by_cases hz : β = 0 ∧ γ = 0
  · rw [hz.1, hz.2]; exact hasArc_equator hf h0.le hπ
  -- The largest constant of Clairaut
  obtain ⟨m, hm⟩ : ∃ m, m = min (cos β) (cos γ) := ⟨_, rfl⟩
  have m0 : 0 < m := by rw [hm]; exact lt_min cβ cγ
  have mβ : m ≤ cos β := by rw [hm]; exact min_le_left _ _
  have mγ : m ≤ cos γ := by rw [hm]; exact min_le_right _ _
  have m1 : m < 1 := by
    have one : ∀ {t : ℝ}, t ∈ Icc (-(π / 2)) (π / 2) → 1 ≤ cos t → t = 0 := fun {t} ht h => by
      have h1 : cos t = cos 0 := by rw [cos_zero]; exact le_antisymm (cos_le_one t) h
      by_contra hne
      have h2 : cos |t| < cos 0 := cos_lt_cos_of_nonneg_of_le_pi_div_two le_rfl (abs_le.2 ht)
        (abs_pos.2 hne)
      rw [cos_abs, h1] at h2; exact lt_irrefl _ h2
    by_contra hcon
    push Not at hcon
    exact hz ⟨one hβ (hcon.trans mβ), one hγ (hcon.trans mγ)⟩
  -- The sides of the equator
  obtain ⟨k, β', γ', hk, hsum⟩ : ∃ (k : ℤ) (β' γ' : ℝ), Sides k β γ β' γ' ∧ 0 ≤ β' + γ' := by
    rcases le_total 0 (β + γ) with h | h
    · exact ⟨0, β, γ, Or.inl ⟨rfl, rfl, rfl⟩, h⟩
    · exact ⟨1, -β, -γ, Or.inr ⟨rfl, rfl, rfl⟩, by linarith⟩
  obtain ⟨cβ', cγ'⟩ := hk.cos_eq
  have hβ' : β' ∈ Icc (-(π / 2)) (π / 2) := by
    rcases hk with ⟨_, rfl, _⟩ | ⟨_, rfl, _⟩
    · exact hβ
    · exact neg_mem_belt hβ
  have hγ' : γ' ∈ Icc (-(π / 2)) (π / 2) := by
    rcases hk with ⟨_, _, rfl⟩ | ⟨_, _, rfl⟩
    · exact hγ
    · exact neg_mem_belt hγ
  let D : ℝ → ℝ := fun S =>
    |lon (ecc f) S (northOf S) (arcOf S β) - lon (ecc f) S (northOf S) (arcOf S γ)|
  let N : ℝ → ℝ := fun S => over (ecc f) S β' γ'
  have cD : ContinuousOn D (Ioo 0 1) := ((continuousOn_lon_arcOf β).sub (continuousOn_lon_arcOf γ)).abs
  have cN : ContinuousOn N (Ioo 0 1) := continuousOn_over β' γ'
  -- Bounds for small constants
  obtain ⟨K, hK⟩ : ∃ K, K = √(1 + |ecc f|) / cos β ^ 2 * (π / 2) + √(1 + |ecc f|) / cos γ ^ 2 * (π / 2) :=
    ⟨_, rfl⟩
  have K0 : 0 < K := by
    have : 0 < √(1 + |ecc f|) := sqrt_pos.2 (by positivity)
    rw [hK]; positivity
  have bD : ∀ S, 0 < S → S ≤ m → D S ≤ S * K := fun S h1 h2 => by
    have a1 := abs_lon_arcOf_le (e := ecc f) h1 (h2.trans_lt m1) (h2.trans mβ)
    have a2 := abs_lon_arcOf_le (e := ecc f) h1 (h2.trans_lt m1) (h2.trans mγ)
    have a3 := abs_sub (lon (ecc f) S (northOf S) (arcOf S β)) (lon (ecc f) S (northOf S) (arcOf S γ))
    calc D S ≤ _ := a3
      _ ≤ _ := add_le_add a1 a2
      _ = S * K := by rw [hK]; ring
  have bN : ∀ S, 0 < S → S ≤ m → π - S * K ≤ N S := fun S h1 h2 => by
    have a1 := abs_lon_arcOf_le (e := ecc f) (β := β') h1 (h2.trans_lt m1) (by rw [cβ']; exact h2.trans mβ)
    have a2 := abs_lon_arcOf_le (e := ecc f) (β := γ') h1 (h2.trans_lt m1) (by rw [cγ']; exact h2.trans mγ)
    rw [cβ'] at a1
    rw [cγ'] at a2
    have a3 := pi_le_turn (C := northOf S) he h1.le
    have a4 : S * K = S * (√(1 + |ecc f|) / cos β ^ 2 * (π / 2)) +
        S * (√(1 + |ecc f|) / cos γ ^ 2 * (π / 2)) := by rw [hK]; ring
    change π - S * K ≤ turn (ecc f) S (northOf S) - lon (ecc f) S (northOf S) (arcOf S β') -
      lon (ecc f) S (northOf S) (arcOf S γ')
    rw [a4]
    linarith [le_abs_self (lon (ecc f) S (northOf S) (arcOf S β')),
      le_abs_self (lon (ecc f) S (northOf S) (arcOf S γ'))]
  -- Both functions agree at the largest constant
  have hjoin : N m ≤ D m := by
    have hcirc := northOf_sq m0.le m1.le
    have n0 := northOf_pos m0.le m1
    have hle : ∀ x, lon (ecc f) m (northOf m) (arcOf m x) ≤ turn (ecc f) m (northOf m) / 2 :=
      fun x => lon_arcOf_le he' m0 m1.le
    have hquart := lon_quarter (e := ecc f) he' hcirc m0
    have hDeq : D m = |lon (ecc f) m (northOf m) (arcOf m β') -
        lon (ecc f) m (northOf m) (arcOf m γ')| := by
      change |lon (ecc f) m (northOf m) (arcOf m β) - lon (ecc f) m (northOf m) (arcOf m γ)| = _
      rcases hk with ⟨_, rfl, rfl⟩ | ⟨_, rfl, rfl⟩
      · rfl
      · have h1 : ∀ x, arcOf m (-x) = -arcOf m x := fun x => by
          unfold arcOf; rw [sin_neg, neg_div, arcsin_neg]
        rw [h1, h1, lon_neg hcirc m0.le, lon_neg hcirc m0.le, abs_sub_comm]
        congr 1; ring
    -- One of both latitudes belongs to the vertex
    have htop : ∀ {x : ℝ}, sin x = northOf m → arcOf m x = π / 2 := fun {x} hx => by
      unfold arcOf; rw [hx, div_self n0.ne', arcsin_one]
    have hsin : 0 ≤ sin β' + sin γ' := by
      have : sin (-γ') ≤ sin β' :=
        sin_le_sin_of_le_of_le_pi_div_two (by linarith [hγ'.2]) hβ'.2 (by linarith)
      rw [sin_neg] at this; linarith
    have hvertex : ∀ {x y : ℝ}, cos x = m → m ≤ cos y → 0 ≤ sin x + sin y →
        arcOf m x = π / 2 ∨ arcOf m y = π / 2 := fun {x y} hx hy hxy => by
      have h1 : sin x ^ 2 = northOf m ^ 2 := by
        have := sin_sq_add_cos_sq x
        rw [hx] at this; linarith
      rcases sq_eq_sq_iff_eq_or_eq_neg.1 h1 with h2 | h2
      · exact Or.inl (htop h2)
      · have h3 := abs_le.1 (abs_sin_le_north m0.le hy)
        exact Or.inr (htop (by linarith))
    have hone : arcOf m β' = π / 2 ∨ arcOf m γ' = π / 2 := by
      rcases le_total (cos β) (cos γ) with h1 | h1
      · have h2 : m = cos β := by rw [hm]; exact min_eq_left h1
        exact hvertex (by rw [cβ', h2]) (by rw [cγ']; exact mγ) hsin
      · have h2 : m = cos γ := by rw [hm]; exact min_eq_right h1
        exact (hvertex (by rw [cγ', h2]) (by rw [cβ']; exact mβ) (by linarith)).symm
    rw [hDeq]
    change turn (ecc f) m (northOf m) - lon (ecc f) m (northOf m) (arcOf m β') -
      lon (ecc f) m (northOf m) (arcOf m γ') ≤ _
    rcases hone with h1 | h1
    · rw [h1, hquart]
      refine le_trans (le_of_eq ?_) (le_abs_self _); ring
    · rw [h1, hquart, abs_sub_comm]
      refine le_trans (le_of_eq ?_) (le_abs_self _); ring
  have small : ∀ {T : ℝ}, 0 < T → ∃ S, 0 < S ∧ S < m ∧ S * K ≤ T := fun {T} hT => by
    refine ⟨min (m / 2) (T / K), lt_min (by positivity) (by positivity),
      (min_le_left _ _).trans_lt (by linarith), ?_⟩
    calc _ ≤ T / K * K := mul_le_mul_of_nonneg_right (min_le_right _ _) K0.le
      _ = T := by field_simp
  rcases le_or_gt Λ (D m) with h1 | h1
  · -- A geodesic without a vertex
    obtain ⟨S₀, s0, s1, s2⟩ := small h0
    obtain ⟨S, hS, hSΛ⟩ := intermediate_value_Icc s1.le
      (cD.mono fun S hS => ⟨s0.trans_le hS.1, hS.2.trans_lt m1⟩) ⟨(bD S₀ s0 s1.le).trans s2, h1⟩
    exact hasArc_direct hf (s0.trans_le hS.1) (hS.2.trans_lt m1) (hS.2.trans mβ) (hS.2.trans mγ) hπ hSΛ
  · by_cases h2 : ∃ S₂, 0 < S₂ ∧ S₂ < m ∧ Λ ≤ N S₂
    · -- A geodesic over a vertex
      obtain ⟨S₂, s0, s1, s2⟩ := h2
      obtain ⟨S, hS, hSΛ⟩ := intermediate_value_Icc' s1.le
        (cN.mono fun S hS => ⟨s0.trans_le hS.1, hS.2.trans_lt m1⟩) ⟨hjoin.trans h1.le, s2⟩
      exact hasArc_over hf hk (s0.trans_le hS.1) (hS.2.trans_lt m1) (hS.2.trans mβ) (hS.2.trans mγ) hπ
        hSΛ
    · -- A meridian over a pole
      push Not at h2
      have h3 : Λ = π := by
        by_contra hne
        have h4 : 0 < π - Λ := by
          rcases hπ.lt_or_eq with h | h
          · linarith
          · exact absurd h hne
        obtain ⟨S₀, s0, s1, s2⟩ := small h4
        linarith [h2 S₀ s0 s1, bN S₀ s0 s1.le]
      rw [h3] at h2 ⊢
      exact hasArc_pole hf hk hβ hγ hsum fun S q1 q2 q3 =>
        (h2 S q1 (by rw [hm]; exact lt_min q2 q3)).le

lemma start_eq_pt (β l : ℝ) : ray f β l 0 0 = pt f β l := by
  ext i
  fin_cases i
  · change ray f β l 0 0 0 = cos β * cos l
    rw [ray_zero, twist_zero]; simp [fore, side]
  · change ray f β l 0 0 1 = cos β * sin l
    rw [ray_one, twist_zero]; simp [fore, side]
  · change ray f β l 0 0 2 = (1 - f) * sin β
    rw [ray_two]; simp [rise]

/-- **A shortest path between any two points** is an arc of a geodesic. -/
theorem exists_shortest_arc (hf : f ≤ 0) {x y : Space} (hx : x ∈ ellipsoid f) (hy : y ∈ ellipsoid f) :
    HasArc f x y := by
  have hf1 : f < 1 := by linarith
  obtain ⟨a, ha⟩ := exists_coordinates hf1 hx
  obtain ⟨c, hc⟩ := exists_coordinates hf1 hy
  rw [start_eq_pt] at ha hc
  have mx := lat_mem (f := f) x
  have my := lat_mem (f := f) y
  have hpole : ∀ {β : ℝ} (l l' : ℝ), 0 = cos β → pt f β l = pt f β l' := fun {β} l l' h => by
    unfold pt; rw [← h, zero_mul, zero_mul, zero_mul, zero_mul]
  rcases (cos_lat_nonneg (f := f) x).eq_or_lt with h1 | h1
  · rw [ha, hc, hpole a c h1]; exact hasArc_of_meridian hf mx my c
  rcases (cos_lat_nonneg (f := f) y).eq_or_lt with h2 | h2
  · rw [ha, hc, hpole c a h2]; exact hasArc_of_meridian hf mx my a
  have h3 : cos (apart x y) = cos (c - a) := by
    have h3 := cos_apart hx hy
    have x0 : x 0 = cos (lat f x) * cos a := congrFun (congrArg (·.ofLp) ha) 0
    have x1 : x 1 = cos (lat f x) * sin a := congrFun (congrArg (·.ofLp) ha) 1
    have y0 : y 0 = cos (lat f y) * cos c := congrFun (congrArg (·.ofLp) hc) 0
    have y1 : y 1 = cos (lat f y) * sin c := congrFun (congrArg (·.ofLp) hc) 1
    apply mul_left_cancel₀ (mul_pos h1 h2).ne'
    rw [h3, x0, x1, y0, y1, cos_sub]; ring
  have hturn : ∀ (β l : ℝ) (n : ℤ), pt f β (l + 2 * n * π) = pt f β l := fun β l n => by
    unfold pt
    rw [show l + 2 * n * π = l + n * (2 * π) by ring, cos_add_int_mul_two_pi, sin_add_int_mul_two_pi]
  -- The point to the east
  have east : ∀ {β γ : ℝ}, β ∈ Icc (-(π / 2)) (π / 2) → γ ∈ Icc (-(π / 2)) (π / 2) → 0 < cos β →
      0 < cos γ → ∀ l, HasArc f (pt f β l) (pt f γ (l + apart x y)) := fun {β γ} hβ hγ cβ cγ l => by
    rcases (apart_nonneg x y).eq_or_lt with h4 | h4
    · rw [← h4, add_zero]; exact hasArc_of_meridian hf hβ hγ l
    · exact hasArc_of_lon hf hβ hγ cβ cγ l h4 (apart_le x y)
  obtain ⟨n, hn | hn⟩ := cos_eq_cos_iff.1 h3
  · have h4 := east mx my h1 h2 a
    have h5 : pt f (lat f y) (a + apart x y) = y := by
      refine Eq.trans ?_ hc.symm
      rw [← hturn _ _ n]; congr 1; linarith
    rw [h5, ← ha] at h4
    exact h4
  · have h4 := east my mx h2 h1 c
    have h5 : pt f (lat f x) (c + apart x y) = x := by
      refine Eq.trans ?_ ha.symm
      rw [← hturn _ a n]; congr 1; linarith
    rw [h5, ← hc] at h4
    exact h4.symm

end Crossings
