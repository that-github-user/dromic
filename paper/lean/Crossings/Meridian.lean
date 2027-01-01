import Crossings.Segments

/-!
# Arcs of meridians are the only shortest paths

`Crossings.OnlyShortest` compares an arc with all other continuous curves. For prolate ellipsoids
`Crossings.onlyShortest_iff` shows which arcs have this property. This file contains examples for every
flattening `f < 1`, and thus for the ellipsoid of the Earth: an arc of a meridian that contains no pole is
the only shortest path between its ends (`Crossings.onlyShortest_meridian`).

A curve between the ends cannot be shorter than the change of its latitude along a meridian. If it leaves
the meridian, then its longitude changes, and it is longer.
-/

open Real Set Filter Topology MeasureTheory

namespace Crossings
namespace Meridian

variable {f : ℝ}

/-- The length of the meridian from the equator to the reduced latitude `β`. -/
noncomputable def climb (f β : ℝ) : ℝ := len (ecc f) 1 β

theorem ww_one (e t : ℝ) : ww e 1 t = √(1 - e * cos t ^ 2) := by
  unfold ww dd
  congr 2
  have := sin_sq_add_cos_sq t
  congr 1
  linarith [this, show (1 * sin t) ^ 2 = sin t ^ 2 by ring]

theorem zero_sq_add_one_sq : (0 : ℝ) ^ 2 + 1 ^ 2 = 1 := by norm_num

theorem strictMono_climb (hf : f < 1) : StrictMono (climb f) :=
  strictMono_len zero_sq_add_one_sq (ecc_lt_one hf)

/-- The smallest value of `w²`. -/
theorem le_one_sub_ecc_mul (c : ℝ) (h0 : 0 ≤ c) (h1 : c ≤ 1) :
    min 1 ((1 - f) ^ 2) ≤ 1 - ecc f * c := by
  have h : 1 - ecc f * c = (1 - c) * 1 + c * (1 - f) ^ 2 := by unfold ecc; ring
  rw [h]
  have a := min_le_left (1 : ℝ) ((1 - f) ^ 2)
  have b := min_le_right (1 : ℝ) ((1 - f) ^ 2)
  nlinarith

theorem abs_climb_sub_le {β γ K : ℝ}
    (hK : ∀ t ∈ uIcc β γ, 1 - ecc f * cos t ^ 2 ≤ K ^ 2) (hK0 : 0 ≤ K) :
    |climb f γ - climb f β| ≤ K * |γ - β| := by
  have h : climb f γ - climb f β = ∫ t in β..γ, ww (ecc f) 1 t := len_sub β γ
  rw [h]
  have := intervalIntegral.norm_integral_le_of_norm_le_const (a := β) (b := γ)
    (f := ww (ecc f) 1) (C := K) (fun t ht => by
      rw [Real.norm_eq_abs, abs_of_nonneg ww_nonneg, ww_one]
      exact sqrt_le_iff.2 ⟨hK0, hK t (uIoc_subset_uIcc ht)⟩)
  simpa using this

set_option maxHeartbeats 1000000 in
/-- Two points close to each other in the belt `c₀ ≤ cos β`: a sum of the change of the latitude along a
meridian and of a multiple of the change of the longitude is not much larger than their distance. -/
theorem belt_step (hf : f < 1) {c₀ A s η : ℝ} (hc : 0 ≤ c₀) (hAs : A ^ 2 + s ^ 2 ≤ 1) (hη : 0 < η) :
    ∃ ρ > 0, ∀ x ∈ ellipsoid f, ∀ y ∈ ellipsoid f, c₀ ≤ cos (lat f x) → c₀ ≤ cos (lat f y) →
      ‖x - y‖ < ρ → A * |climb f (lat f y) - climb f (lat f x)| +
        s * (2 * c₀ / π) * apart x y ≤ (1 + η) * ‖x - y‖ := by
  have hb : 0 < 1 - f := by linarith
  set μ := min 1 ((1 - f) ^ 2) with hμ
  have hμ0 : 0 < μ := lt_min one_pos (by positivity)
  set e := ecc f with he
  set r := √μ with hr
  have hr0 : 0 < r := sqrt_pos.2 hμ0
  have hr2 : r ^ 2 = μ := sq_sqrt hμ0.le
  set d := min 1 (min η (η * μ / (|e| + 1))) with hd
  have hd0 : 0 < d := lt_min one_pos (lt_min hη (by positivity))
  have d1 : d ≤ 1 := min_le_left _ _
  have d2 : d ≤ η := (min_le_right _ _).trans (min_le_left _ _)
  have d3 : |e| * d ≤ η * μ := by
    have h : d ≤ η * μ / (|e| + 1) := (min_le_right _ _).trans (min_le_right _ _)
    rw [le_div_iff₀ (by positivity)] at h
    nlinarith [abs_nonneg e]
  refine ⟨2 * r * d / π, by positivity, fun x hx y hy hcx hcy hu => ?_⟩
  obtain ⟨u, hudef⟩ : ∃ u, u = ‖x - y‖ := ⟨_, rfl⟩
  have hu0 : 0 ≤ u := by rw [hudef]; exact norm_nonneg _
  rw [← hudef] at hu ⊢
  have hchord := chord hf hx hy
  rw [← hudef] at hchord
  have hβx := lat_mem (f := f) x
  have hβy := lat_mem (f := f) y
  have hφ0 := apart_nonneg x y
  have hφπ := apart_le x y
  generalize lat f x = β at *
  generalize lat f y = γ at *
  generalize apart x y = φ at *
  obtain ⟨δ, hδ⟩ : ∃ δ, δ = |γ - β| := ⟨_, rfl⟩
  have hδ0 : 0 ≤ δ := by rw [hδ]; exact abs_nonneg _
  have hδπ : δ ≤ π := by rw [hδ, abs_le]; constructor <;> linarith [hβx.1, hβx.2, hβy.1, hβy.2]
  have hsin : sin ((β - γ) / 2) ^ 2 = sin (δ / 2) ^ 2 := by
    rw [hδ]
    rcases abs_cases (γ - β) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h]
    · rw [show (γ - β) / 2 = -((β - γ) / 2) by ring, sin_neg]; ring
    · congr 2; ring
  rw [hsin] at hchord
  obtain ⟨W, hWdef⟩ : ∃ W, W = 1 - e * cos ((β + γ) / 2) ^ 2 := ⟨_, rfl⟩
  have hW : μ ≤ W := by rw [hWdef]; exact le_one_sub_ecc_mul _ (sq_nonneg _) (cos_sq_le_one _)
  rw [← hWdef] at hchord
  have hpi := pi_pos
  have hsδ : 0 ≤ sin (δ / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
  have hsφ : 0 ≤ sin (φ / 2) := sin_nonneg_of_nonneg_of_le_pi (by linarith) (by linarith)
  have hcc : c₀ * c₀ ≤ cos β * cos γ := mul_le_mul hcx hcy hc (hc.trans hcx)
  have hcc0 : 0 ≤ cos β * cos γ := (mul_nonneg hc hc).trans hcc
  -- the difference of the latitudes is small
  have hδd : δ ≤ d := by
    have h1 : 2 * r * sin (δ / 2) ≤ u := by
      refine le_of_sq_le_sq ?_ hu0
      rw [hchord, mul_pow, mul_pow, hr2]
      nlinarith [mul_le_mul_of_nonneg_left hW (sq_nonneg (sin (δ / 2))), mul_nonneg hcc0 (sq_nonneg (sin (φ / 2)))]
    have h2 := mul_le_sin (x := δ / 2) (by linarith) (by linarith)
    have h3 : 2 / π * (δ / 2) = δ / π := by ring
    rw [h3] at h2
    have h4 : 2 * r * (δ / π) < 2 * r * d / π :=
      ((mul_le_mul_of_nonneg_left h2 (by positivity)).trans h1).trans_lt hu
    have h5 : 2 * r * (δ / π) = 2 * r * δ / π := by ring
    rw [h5, div_lt_div_iff_of_pos_right hpi] at h4
    exact (lt_of_mul_lt_mul_left h4 (by positivity)).le
  -- the length of the meridian
  have m1 : |climb f γ - climb f β| ^ 2 ≤ (1 + η) ^ 2 * (4 * sin (δ / 2) ^ 2 * W) := by
    have hKpos : 0 ≤ W * (1 + η) := mul_nonneg (hμ0.le.trans hW) (by linarith)
    have hK : ∀ t ∈ uIcc β γ, 1 - e * cos t ^ 2 ≤ √(W * (1 + η)) ^ 2 := fun t ht => by
      rw [sq_sqrt hKpos]
      have ht2 : |t - (β + γ) / 2| ≤ δ / 2 := by
        rw [hδ]
        rcases le_total β γ with h | h
        · rw [uIcc_of_le h] at ht
          rw [abs_of_nonneg (by linarith : 0 ≤ γ - β), abs_le]
          constructor <;> linarith [ht.1, ht.2]
        · rw [uIcc_of_ge h] at ht
          rw [abs_of_nonpos (by linarith : γ - β ≤ 0), abs_le]
          constructor <;> linarith [ht.1, ht.2]
      have h1 : |cos t ^ 2 - cos ((β + γ) / 2) ^ 2| ≤ δ := by
        have h2 := (abs_cos_sub_cos_le t ((β + γ) / 2)).trans ht2
        have h3 : |cos t + cos ((β + γ) / 2)| ≤ 2 := by
          refine (abs_add_le _ _).trans ?_
          linarith [abs_cos_le_one t, abs_cos_le_one ((β + γ) / 2)]
        rw [show cos t ^ 2 - cos ((β + γ) / 2) ^ 2 = (cos t - cos ((β + γ) / 2)) * (cos t + cos ((β + γ) / 2)) by
          ring, abs_mul]
        calc _ ≤ δ / 2 * 2 := mul_le_mul h2 h3 (abs_nonneg _) (by linarith)
          _ = δ := by ring
      have h2 : e * cos ((β + γ) / 2) ^ 2 - e * cos t ^ 2 ≤ |e| * δ := by
        rw [← mul_sub]
        refine (le_abs_self _).trans ?_
        rw [abs_mul, abs_sub_comm]
        exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
      have h3 : |e| * δ ≤ η * W :=
        ((mul_le_mul_of_nonneg_left hδd (abs_nonneg _)).trans d3).trans (mul_le_mul_of_nonneg_left hW hη.le)
      rw [hWdef] at h3 ⊢
      linarith
    have h1 := abs_climb_sub_le hK (sqrt_nonneg _)
    rw [← hδ] at h1
    have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2
    rw [mul_pow, sq_sqrt hKpos] at h2
    have h3 := sq_le_chord hδ0 (hδd.trans d1)
    have h4 : δ ^ 2 ≤ (1 + η) * (4 * sin (δ / 2) ^ 2) := by
      refine h3.trans (mul_le_mul_of_nonneg_right ?_ (by positivity))
      nlinarith [hδd.trans d1, hδd.trans d2]
    calc _ ≤ W * (1 + η) * δ ^ 2 := h2
      _ ≤ W * (1 + η) * ((1 + η) * (4 * sin (δ / 2) ^ 2)) := mul_le_mul_of_nonneg_left h4 hKpos
      _ = _ := by ring
  -- the longitudes
  have m2 : (2 * c₀ / π * φ) ^ 2 ≤ (1 + η) ^ 2 * (4 * (cos β * cos γ) * sin (φ / 2) ^ 2) := by
    have h2 := mul_le_sin (x := φ / 2) (by linarith) (by linarith)
    have h3 : 2 / π * (φ / 2) = φ / π := by ring
    rw [h3] at h2
    have h4 : 0 ≤ φ / π := by positivity
    have h5 := pow_le_pow_left₀ h4 h2 2
    have h6 : (2 * c₀ / π * φ) ^ 2 = 4 * (c₀ * c₀) * (φ / π) ^ 2 := by ring
    rw [h6]
    have h7 : 4 * (c₀ * c₀) * (φ / π) ^ 2 ≤ 4 * (cos β * cos γ) * sin (φ / 2) ^ 2 :=
      mul_le_mul (by linarith) h5 (by positivity) (by linarith)
    have h8 : 0 ≤ 4 * (cos β * cos γ) * sin (φ / 2) ^ 2 := by positivity
    exact h7.trans (le_mul_of_one_le_left h8 (one_le_pow₀ (by linarith)))
  refine le_of_sq_le_sq ?_ (by positivity)
  have h1 : (A * |climb f γ - climb f β| + s * (2 * c₀ / π) * φ) ^ 2 ≤
      (A ^ 2 + s ^ 2) * (|climb f γ - climb f β| ^ 2 + (2 * c₀ / π * φ) ^ 2) := by
    nlinarith [sq_nonneg (A * (2 * c₀ / π * φ) - s * |climb f γ - climb f β|)]
  have h2 : 0 ≤ |climb f γ - climb f β| ^ 2 + (2 * c₀ / π * φ) ^ 2 := by positivity
  have h3 := h1.trans (mul_le_of_le_one_left h2 hAs)
  have h4 := h3.trans (add_le_add m1 m2)
  rw [mul_pow, hchord]
  refine h4.trans (le_of_eq ?_)
  ring

/-- A lower bound for the length of every curve in the belt `c₀ ≤ cos β`. -/
theorem belt_bound (hf : f < 1) {c₀ A s : ℝ} (hc₀ : 0 ≤ c₀) (hA : 0 ≤ A) (hs : 0 ≤ s)
    (hAs : A ^ 2 + s ^ 2 ≤ 1) {c : ℝ → Space} {p q l : ℝ} (hpq : p ≤ q) (hc : ContinuousOn c (Icc p q))
    (hm : ∀ t ∈ Icc p q, c t ∈ ellipsoid f) (hT : ∀ t ∈ Icc p q, c₀ ≤ cos (lat f (c t))) (hl : 0 ≤ l)
    (hv : eVariationOn c (Icc p q) ≤ ENNReal.ofReal l) :
    A * |climb f (lat f (c q)) - climb f (lat f (c p))| + s * (2 * c₀ / π) * apart (c p) (c q) ≤ l := by
  refine le_of_local (T := {x | x ∈ ellipsoid f ∧ c₀ ≤ cos (lat f x)})
    (N := fun x y => A * |climb f (lat f y) - climb f (lat f x)| + s * (2 * c₀ / π) * apart x y)
    (fun x hx => ?_) (fun x y z => ?_) (fun η hη => ?_) hpq hc (fun t ht => ⟨hm t ht, hT t ht⟩) hl hv
  · rw [sub_self, abs_zero, mul_zero, zero_add]
    rcases hc₀.eq_or_lt with h | h
    · rw [← h]; simp
    · have h1 : hor x ≠ 0 := fun h2 => by
        have := norm_hor hx.1
        rw [h2, norm_zero] at this
        linarith [hx.2]
      rw [apart, InnerProductGeometry.angle_self h1, mul_zero]
  · have h1 := mul_le_mul_of_nonneg_left (apart_triangle x y z) (show 0 ≤ s * (2 * c₀ / π) by positivity)
    have h2 := mul_le_mul_of_nonneg_left (abs_sub_le (climb f (lat f z)) (climb f (lat f y)) (climb f (lat f x))) hA
    linarith
  · obtain ⟨ρ, hρ, h⟩ := belt_step hf hc₀ hAs hη
    exact ⟨ρ, hρ, fun x hx y hy hxy => h x hx.1 y hy.1 hx.2 hy.2 hxy⟩

end Meridian

open Meridian

variable {f : ℝ}

/-- **An arc of a meridian without a pole is the only shortest path between its ends**, for every `f < 1`. -/
theorem onlyShortest_meridian (hf : f < 1) {g : Geodesic} (hS : g.S = 0) {u v : ℝ} (hu : -(π / 2) < u)
    (hv : v < π / 2) (huv : u ≤ v) : OnlyShortest f g u v := by
  have hC := C_of_meridian hS
  have hb : (1 - f) ≠ 0 := by linarith
  have mono := strictMono_climb hf
  have ub : u ∈ Icc (-(π / 2)) (π / 2) := ⟨hu.le, by linarith⟩
  have vb : v ∈ Icc (-(π / 2)) (π / 2) := ⟨by linarith, hv.le⟩
  have latg : ∀ σ ∈ Icc (-(π / 2)) (π / 2), lat f (g.point f σ) = σ := fun σ h => by
    rw [g.lat_point hf, hC, one_mul, arcsin_sin h.1 h.2]
  intro c p q hc hF
  by_contra hcon
  push Not at hcon
  rw [g.eVariationOn_point hf huv] at hcon
  have hlen : g.length f v - g.length f u = climb f v - climb f u := by unfold Geodesic.length climb; rw [hC]
  rw [hlen] at hcon
  have hL : 0 ≤ climb f v - climb f u := sub_nonneg.2 (mono.monotone huv)
  have hfin := ne_top_of_le_ne_top ENNReal.ofReal_ne_top hcon
  have sub : ∀ {a b : ℝ}, p ≤ a → b ≤ q → eVariationOn c (Icc a b) ≠ ⊤ := fun ha hb =>
    ne_top_of_le_ne_top hfin (eVariationOn.mono c (Icc_subset_Icc ha hb))
  have split : ∀ {a b d : ℝ}, p ≤ a → a ≤ b → b ≤ d → d ≤ q → (eVariationOn c (Icc a d)).toReal =
      (eVariationOn c (Icc a b)).toReal + (eVariationOn c (Icc b d)).toReal :=
    fun {a b d} ha hab hbd hd => by
      have h1 := eVariationOn.Icc_add_Icc c (s := univ) hab hbd (mem_univ _)
      simp only [univ_inter] at h1
      rw [← h1, ENNReal.toReal_add (sub ha (hbd.trans hd)) (sub (ha.trans hab) hd)]
  have total : (eVariationOn c (Icc p q)).toReal ≤ climb f v - climb f u := ENNReal.toReal_le_of_le_ofReal hL hcon
  -- the bound for a part of the curve
  have part : ∀ {c₀ A s a b : ℝ}, 0 ≤ c₀ → 0 ≤ A → 0 ≤ s → A ^ 2 + s ^ 2 ≤ 1 →
      p ≤ a → a ≤ b → b ≤ q → (∀ t ∈ Icc a b, c₀ ≤ cos (lat f (c t))) →
      A * |climb f (lat f (c b)) - climb f (lat f (c a))| + s * (2 * c₀ / π) * apart (c a) (c b) ≤
        (eVariationOn c (Icc a b)).toReal := fun {c₀ A s a b} h1 h2 h3 h4 ha hab hb' h5 =>
    belt_bound hf h1 h2 h3 h4 hab (hc.continuousOn.mono (Icc_subset_Icc ha hb'))
      (fun t ht => hc.mem t ⟨ha.trans ht.1, ht.2.trans hb'⟩) h5 ENNReal.toReal_nonneg
      (ENNReal.ofReal_toReal (sub ha hb')).ge
  have flat : ∀ {a b : ℝ}, p ≤ a → a ≤ b → b ≤ q →
      |climb f (lat f (c b)) - climb f (lat f (c a))| ≤ (eVariationOn c (Icc a b)).toReal := fun ha hab hb' => by
    have := part (c₀ := 0) (A := 1) (s := 0) le_rfl zero_le_one le_rfl (by norm_num) ha hab hb'
      fun t _ => cos_lat_nonneg _
    simpa using this
  have lp : lat f (c p) = u := by rw [hc.start, latg u ub]
  have lq : lat f (c q) = v := by rw [hc.finish, latg v vb]
  -- all latitudes lie between those of the ends
  have range : ∀ t ∈ Icc p q, lat f (c t) ∈ Icc u v := fun t ht => by
    have h1 := flat le_rfl ht.1 ht.2
    have h2 := flat ht.1 ht.2 le_rfl
    have h3 := split le_rfl ht.1 ht.2 le_rfl
    rw [lp] at h1
    rw [lq] at h2
    have h4 := neg_abs_le (climb f (lat f (c t)) - climb f u)
    have h5 := le_abs_self (climb f (lat f (c t)) - climb f u)
    have h6 := le_abs_self (climb f v - climb f (lat f (c t)))
    have h7 := neg_abs_le (climb f v - climb f (lat f (c t)))
    exact ⟨mono.le_iff_le.1 (by linarith), mono.le_iff_le.1 (by linarith)⟩
  -- the belt
  set c₀ := min (cos u) (cos v) with hc₀
  have cu : 0 < cos u := cos_pos_of_mem_Ioo ⟨hu, by linarith⟩
  have cv : 0 < cos v := cos_pos_of_mem_Ioo ⟨by linarith, hv⟩
  have hc0 : 0 < c₀ := lt_min cu cv
  have belt : ∀ t ∈ Icc p q, c₀ ≤ cos (lat f (c t)) := fun t ht =>
    le_cos_between ub vb (by rw [uIcc_of_le huv]; exact range t ht) (min_le_left _ _) (min_le_right _ _)
  -- the longitude does not change
  have same : ∀ t ∈ Icc p q, apart (c p) (c t) = 0 := fun t ht => by
    by_contra hne
    obtain ⟨a, hadef⟩ : ∃ a, a = apart (c p) (c t) := ⟨_, rfl⟩
    have ha : 0 < a := by rw [hadef]; exact (apart_nonneg _ _).lt_of_ne (Ne.symm hne)
    have hr := range t ht
    have h2 := flat ht.1 ht.2 le_rfl
    have h3 := split le_rfl ht.1 ht.2 le_rfl
    rw [lq, abs_of_nonneg (sub_nonneg.2 (mono.monotone hr.2))] at h2
    obtain ⟨m, hm⟩ : ∃ m, m = climb f (lat f (c t)) - climb f u := ⟨_, rfl⟩
    have hm0 : 0 ≤ m := by rw [hm]; exact sub_nonneg.2 (mono.monotone hr.1)
    obtain ⟨k, hk⟩ : ∃ k, k = 2 * c₀ / π * a := ⟨_, rfl⟩
    have hk0 : 0 < k := by rw [hk]; positivity
    obtain ⟨s, hs⟩ : ∃ s, s = min 1 (k / (2 * (m + 1))) := ⟨_, rfl⟩
    have hs0 : 0 < s := by rw [hs]; exact lt_min one_pos (by positivity)
    have hs1 : s ≤ 1 := by rw [hs]; exact min_le_left _ _
    have hs2 : s * (2 * (m + 1)) ≤ k := by
      have : s ≤ k / (2 * (m + 1)) := by rw [hs]; exact min_le_right _ _
      rwa [le_div_iff₀ (by positivity)] at this
    have hs3 : s ^ 2 ≤ 1 := pow_le_one₀ hs0.le hs1
    have h1 := part (c₀ := c₀) (A := 1 - s ^ 2) (s := s) hc0.le (by linarith) hs0.le (by nlinarith [sq_nonneg s])
      le_rfl ht.1 ht.2 fun t' ht' => belt t' ⟨ht'.1, ht'.2.trans ht.2⟩
    rw [lp, ← hm, abs_of_nonneg hm0, ← hadef, mul_assoc s, ← hk] at h1
    have h5 : s * k ≤ s * (s * m) := by nlinarith
    have h6 : k ≤ s * m := le_of_mul_le_mul_left h5 hs0
    nlinarith [mul_nonneg hs0.le hm0]
  have on : ∀ t ∈ Icc p q, c t = g.point f (lat f (c t)) := fun t ht => by
    have hx := hc.mem t ht
    have h1 := cos_apart (hc.mem p (left_mem_Icc.2 hc.le)) hx
    rw [same t ht, cos_zero, mul_one, lp, hc.start, meridian_eq_pt g hS] at h1
    have h2 := cos_lat_sq hx
    have h5 := sin_lat hx
    have e0 : pt f u g.node 0 = cos u * cos g.node := rfl
    have e1 : pt f u g.node 1 = cos u * sin g.node := rfl
    rw [e0, e1] at h1
    have h3 : cos (lat f (c t)) = cos g.node * c t 0 + sin g.node * c t 1 :=
      mul_left_cancel₀ cu.ne' (by linarith)
    have h4 : (c t 0 - cos (lat f (c t)) * cos g.node) ^ 2 + (c t 1 - cos (lat f (c t)) * sin g.node) ^ 2 = 0 := by
      linear_combination (-1 : ℝ) * h2 + (2 * cos (lat f (c t))) * h3 +
        (cos (lat f (c t)) ^ 2) * sin_sq_add_cos_sq g.node
    obtain ⟨a0, a1⟩ := eq_zero_of_sq_add h4
    rw [meridian_eq_pt g hS]
    ext i
    fin_cases i
    · change c t 0 = cos (lat f (c t)) * cos g.node; linarith
    · change c t 1 = cos (lat f (c t)) * sin g.node; linarith
    · change c t 2 = (1 - f) * sin (lat f (c t)); rw [h5]; field_simp
  refine hF ⟨fun t => lat f (c t), ?_, ?_, lp, lq, on⟩
  · unfold lat
    exact continuous_arcsin.comp_continuousOn
      (((EuclideanSpace.proj (𝕜 := ℝ) (2 : Fin 3)).continuous.comp_continuousOn hc.continuousOn).div_const _)
  · intro a ha b hb hab
    by_contra hlt
    push Not at hlt
    have h1 := (le_abs_self _).trans (flat le_rfl ha.1 ha.2)
    have h2 := (le_abs_self _).trans (flat hb.1 hb.2 le_rfl)
    rw [lp] at h1
    rw [lq] at h2
    have h3 := split le_rfl ha.1 ha.2 le_rfl
    have h4 := split ha.1 hab hb.2 le_rfl
    have h5 : 0 ≤ (eVariationOn c (Icc a b)).toReal := ENNReal.toReal_nonneg
    have h6 := mono hlt
    linarith

/-- An example: the meridian between the reduced latitudes of one radian south and north. -/
theorem onlyShortest_meridian_radian (f : ℝ) (hf : f < 1) (l : ℝ) : OnlyShortest f (meridian l) (-1) 1 := by
  have h : (1 : ℝ) < π / 2 := by
    have := cos_one_pos
    by_contra hcon
    push Not at hcon
    exact absurd (cos_nonpos_of_pi_div_two_le_of_le hcon (by linarith [two_le_pi])) (not_le.2 this)
  exact onlyShortest_meridian hf (meridian_S l) (by linarith) h (by norm_num)

end Crossings
