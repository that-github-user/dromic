import Crossings.Meeting
import Crossings.Segments

/-!
# Rays on the ellipsoid

A point is given by its height and its longitude. This file translates a geodesic into the height and the
longitude of a ray, and it proves with the triangle inequality how the lengths of two rays to a common point
are related to the lengths up to the cut points.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Height and longitude -/

section spot

variable {f e z z' l l' β a s τ : ℝ} {g : Geodesic}

/-- The point with the sine `z` of the reduced latitude and with the longitude `l`. -/
noncomputable def spot (f z l : ℝ) : Space := !₂[√(1 - z ^ 2) * cos l, √(1 - z ^ 2) * sin l, (1 - f) * z]

lemma spot_eq_iff (hf : f < 1) (hz : z ^ 2 < 1) :
    spot f z l = spot f z' l' ↔ z = z' ∧ ∃ k : ℤ, l = l' + 2 * π * k := by
  have h1 : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  constructor
  · intro h
    have h0 := congrFun (congrArg (·.ofLp) h) 0
    have h2 := congrFun (congrArg (·.ofLp) h) 1
    have h3 := congrFun (congrArg (·.ofLp) h) 2
    change √(1 - z ^ 2) * cos l = √(1 - z' ^ 2) * cos l' at h0
    change √(1 - z ^ 2) * sin l = √(1 - z' ^ 2) * sin l' at h2
    change (1 - f) * z = (1 - f) * z' at h3
    have h4 := mul_left_cancel₀ h1 h3
    refine ⟨h4, ?_⟩
    rw [← h4] at h0 h2
    exact angles_eq (sqrt_pos.2 (by linarith)) h0 h2
  · rintro ⟨rfl, k, rfl⟩
    unfold spot
    rw [show l' + 2 * π * k = l' + k * (2 * π) by ring, cos_add_int_mul_two_pi, sin_add_int_mul_two_pi]

lemma spot_congr {k : ℤ} (h : l = l' + 2 * π * k) : spot f z l = spot f z l' := by
  unfold spot
  rw [h, show l' + 2 * π * k = l' + k * (2 * π) by ring, cos_add_int_mul_two_pi, sin_add_int_mul_two_pi]

lemma pt_eq_spot (h : 0 ≤ cos β) : pt f β l = spot f (sin β) l := by
  unfold pt spot
  rw [show 1 - sin β ^ 2 = cos β ^ 2 by linarith [sin_sq_add_cos_sq β], sqrt_sq h]

lemma Geodesic.point_eq_spot (hf : f < 1) (hS : 0 < g.S) (σ : ℝ) :
    g.point f σ = spot f (g.C * sin σ) (g.node + lon (ecc f) g.S g.C σ) := by
  obtain ⟨h1, h2⟩ := polar' g.circle hS (ecc_lt_one hf) g.node σ
  unfold Geodesic.point spot Geodesic.angle
  rw [h1, h2]; rfl

/-- **From a geodesic to a ray.** The direction `s` along the geodesic is also the direction in which the
longitude changes. -/
theorem Geodesic.exists_side (hf : f < 1) (g : Geodesic) (hS : 0 < g.S) (q : ℝ) (hs : s = 1 ∨ s = -1)
    (hβ : 0 < cos β) (h : g.point f q = spot f (sin β) l) : ∃ a ∈ Ioo 0 π, clairaut β a = g.S ∧ ∀ τ,
      g.point f (q + s * τ) = spot f (rise β a τ) (l + s * swing (ecc f) β a τ) ∧
      s * (g.length f (q + s * τ) - g.length f q) = reach (ecc f) β a τ ∧
      s * (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) = swing (ecc f) β a τ := by
  have he := ecc_lt_one hf
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have ss : s * s = 1 := by rcases hs with rfl | rfl <;> norm_num
  obtain ⟨α, hK, hτ⟩ := g.exists_ray hf q (by rw [h, start_eq_pt, pt_eq_spot hβ.le]) hs
  have ca : cos (arccos (cos α)) = cos α := cos_arccos (neg_one_le_cos α) (cos_le_one α)
  have sa : cos β * sin (arccos (cos α)) = g.S := by
    have h1 : sin (arccos (cos α)) = |sin α| := by
      rw [sin_arccos, ← sqrt_sq_eq_abs]; congr 1; linarith [sin_sq_add_cos_sq α]
    rw [h1, ← abs_of_pos hβ, ← abs_mul]
    unfold clairaut at hK
    rw [hK, abs_mul, abs_of_pos hS]
    rcases hs with rfl | rfl <;> simp
  have sp : 0 < sin (arccos (cos α)) := by
    by_contra hcon
    push Not at hcon
    linarith [mul_nonpos_of_nonneg_of_nonpos hβ.le hcon]
  have ma : arccos (cos α) ∈ Ioo 0 π := by
    refine ⟨(arccos_nonneg _).lt_of_ne fun h0 => ?_, (arccos_le_pi _).lt_of_ne fun h0 => ?_⟩
    · rw [← h0, sin_zero] at sp; exact lt_irrefl _ sp
    · rw [h0, sin_pi] at sp; exact lt_irrefl _ sp
  generalize arccos (cos α) = a at ca sa sp ma
  have hSa : clairaut β a = g.S := sa
  have hz : ∀ τ, g.C * sin (q + s * τ) = rise β a τ := fun τ => by
    have h1 := congrFun (congrArg (·.ofLp) (hτ τ).1) 2
    rw [rise_congr ca]
    exact mul_left_cancel₀ h1f h1
  have hlon : ∀ τ, s * (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) =
      swing (ecc f) β a τ := by
    have d : ∀ τ, HasDerivAt (fun τ => s * (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) -
        swing (ecc f) β a τ) 0 τ := fun τ => by
      have d1 : HasDerivAt (fun τ => q + s * τ) s τ := by
        simpa using ((hasDerivAt_id' τ).const_mul s).const_add q
      have d2 := (hasDerivAt_lon (e := ecc f) g.circle hS.le (q + s * τ)).comp τ d1
      refine (((d2.sub_const _).const_mul s).fun_sub
        (hasDerivAt_swing_arc (by rw [hSa]; exact hS) τ)).congr_deriv ?_
      unfold ww dd rad vel
      rw [hz, hSa]
      linear_combination (g.S * √(1 - ecc f * (1 - rise β a τ ^ 2)) / (1 - rise β a τ ^ 2)) * ss
    intro τ
    have h1 := is_const_of_deriv_eq_zero (fun τ => (d τ).differentiableAt) (fun τ => (d τ).deriv) τ 0
    simp only [mul_zero, add_zero, sub_self, swing_zero] at h1
    linarith
  refine ⟨a, ma, hSa, fun τ => ⟨?_, by rw [(hτ τ).2, reach_congr ca], hlon τ⟩⟩
  -- The longitude of the start
  have h1 := h
  have hz0 := hz 0
  have r0 : rise β a 0 = sin β := by unfold rise; simp
  rw [mul_zero, add_zero, r0] at hz0
  rw [g.point_eq_spot hf hS, hz0] at h1
  obtain ⟨-, k, hk⟩ := (spot_eq_iff hf (by nlinarith [sin_sq_add_cos_sq β, sq_pos_of_pos hβ])).1 h1
  rw [g.point_eq_spot hf hS, hz]
  refine spot_congr (k := k) ?_
  linear_combination hk + s * hlon τ - (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) * ss

/-- **From a ray to a geodesic.** -/
theorem exists_geodesic_side (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (l : ℝ)
    (hs : s = 1 ∨ s = -1) : ∃ (g : Geodesic) (q : ℝ), g.S = clairaut β a ∧ ∀ τ,
      g.point f (q + s * τ) = spot f (rise β a τ) (l + s * swing (ecc f) β a τ) ∧
      s * (g.length f (q + s * τ) - g.length f q) = reach (ecc f) β a τ ∧
      s * (lon (ecc f) g.S g.C (q + s * τ) - lon (ecc f) g.S g.C q) = swing (ecc f) β a τ := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have hSa := clairaut_pos hβ ha
  obtain ⟨g, q, s', hs', hK, hτ⟩ := exists_geodesic hf β l (s * a)
  have hK' : clairaut β (s * a) = s * clairaut β a := by
    unfold clairaut
    rcases hs with rfl | rfl
    · simp
    · rw [neg_one_mul, sin_neg]; ring
  have hS0 := g.S_nonneg
  have hs2 : s' = s ∧ g.S = clairaut β a := by
    rw [hK'] at hK
    rcases hs with rfl | rfl <;> rcases hs' with rfl | rfl <;>
      first
      | exact ⟨rfl, by linarith⟩
      | (exfalso; linarith)
  obtain ⟨rfl, hgS⟩ := hs2
  have hS : 0 < g.S := by rw [hgS]; exact hSa
  have h0 := (hτ 0).1
  rw [mul_zero, add_zero, ray_start _ 0, start_eq_pt, pt_eq_spot hβ.le] at h0
  obtain ⟨a', ha', _, h⟩ := g.exists_side hf hS q hs hβ h0.symm
  have cc : cos (s' * a) = cos a := by
    rcases hs with rfl | rfl
    · rw [one_mul]
    · rw [neg_one_mul, cos_neg]
  have e1 : a' = a := by
    have h1 := congrFun (congrArg (·.ofLp) ((hτ (π / 2)).1.trans (h (π / 2)).1)) 2
    change (1 - f) * rise β (s' * a) (π / 2) = (1 - f) * rise β a' (π / 2) at h1
    have h2 := mul_left_cancel₀ h1f h1
    unfold rise at h2
    simp only [cos_pi_div_two, sin_pi_div_two, zero_mul, one_mul, zero_add, cc] at h2
    exact injOn_cos ⟨ha'.1.le, ha'.2.le⟩ ⟨ha.1.le, ha.2.le⟩ (mul_right_cancel₀ hβ.ne' h2).symm
  rw [e1] at h
  exact ⟨g, q, hgS, h⟩

end spot

/-! ### Lengths to a common point -/

section lengths

variable {e f b β a A s l τ τ₁ τ₂ a₁ a₂ s₁ s₂ D : ℝ}

/-- The point at the arc `τ` of the ray with the azimuth `a`, to the east for `s = 1` and to the west for
`s = -1`. -/
noncomputable def place (f β l s a τ : ℝ) : Space := spot f (rise β a τ) (l + s * swing (ecc f) β a τ)

lemma place_start : place f β l s a 0 = spot f (sin β) l := by
  unfold place rise; simp [swing_zero]

lemma height_sq (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) : rise β a τ ^ 2 < 1 := by
  have := rad_pos (τ := τ) (clairaut_pos hβ ha); unfold rad at this; linarith

lemma linked_place (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1) (u v : ℝ) :
    Linked f (place f β l s a u) (place f β l s a v) |reach (ecc f) β a v - reach (ecc f) β a u| := by
  obtain ⟨g, q, _, h⟩ := exists_geodesic_side hf hβ ha l hs
  have := Linked.geodesic g hf (q + s * u) (q + s * v)
  rw [(h u).1, (h v).1] at this
  refine this.mono (le_of_eq ?_)
  rw [← (h u).2.1, ← (h v).2.1, ← mul_sub, abs_mul]
  have : |s| = 1 := by rcases hs with rfl | rfl <;> simp
  rw [this, one_mul]; congr 1; ring

lemma mono_reach (he : e < 1) : StrictMono (reach e β a) := strictMono_reach he

lemma linked_start (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1) (h : 0 ≤ τ) :
    Linked f (spot f (sin β) l) (place f β l s a τ) (reach (ecc f) β a τ) := by
  have h1 := linked_place (l := l) hf hβ ha hs 0 τ
  have h2 := (mono_reach (β := β) (a := a) (ecc_lt_one hf)).monotone h
  rw [reach_zero] at h1 h2
  rwa [place_start, sub_zero, abs_of_nonneg h2] at h1

/-- Up to a change of the longitude by `π` a ray is a shortest path. -/
lemma reach_le_of_linked (hf : f ≤ 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1)
    (h0 : 0 ≤ τ) (h : swing (ecc f) β a τ ≤ π)
    (hD : Linked f (spot f (sin β) l) (place f β l s a τ) D) : reach (ecc f) β a τ ≤ D := by
  have hf1 : f < 1 := by linarith
  obtain ⟨g, q, hgS, hg⟩ := exists_geodesic_side hf1 hβ ha l hs
  have hS : 0 < g.S := by rw [hgS]; exact clairaut_pos hβ ha
  have as : |s| = 1 := by rcases hs with rfl | rfl <;> simp
  have h1 := (strictMono_swing (e := ecc f) (β := β) (α := a) (ecc_lt_one hf1)
    (clairaut_pos hβ ha)).monotone h0
  rw [swing_zero] at h1
  have h2 := isShortest_of_lon hf g hS (q := q) (c := q + s * τ) (by
    rw [← one_mul |_|, ← as, ← abs_mul, (hg τ).2.2, abs_of_nonneg h1]; exact h)
  have h3 := h2 D (by
    have h4 := (hg 0).1
    rw [mul_zero, add_zero] at h4
    rw [h4, (hg τ).1]
    unfold place at hD
    rwa [show spot f (sin β) l = spot f (rise β a 0) (l + s * swing (ecc f) β a 0) from place_start.symm] at hD)
  have h5 := (mono_reach (β := β) (a := a) (ecc_lt_one hf1)).monotone h0
  rw [reach_zero] at h5
  rwa [← one_mul |_|, ← as, ← abs_mul, (hg τ).2.1, abs_of_nonneg h5] at h3

/-- **Behind the cut point.** Every way back to the start is at least as long as the way from there to the
cut point. -/
lemma two_cut_le (hf : f ≤ 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1)
    (h : π ≤ swing (ecc f) β a τ) (hD : Linked f (spot f (sin β) l) (place f β l s a τ) D) :
    2 * cut (ecc f) β a ≤ reach (ecc f) β a τ + D := by
  have hf1 : f < 1 := by linarith
  have he := ecc_nonpos hf
  have hS := clairaut_pos hβ ha
  have hZ := swing_arcOn (e := ecc f) he hS π
  have h1 : arcOn (ecc f) β a π ≤ τ := by
    rw [← (strictMono_swing (e := ecc f) (ecc_lt_one hf1) hS).le_iff_le, hZ]; exact h
  have h2 := (mono_reach (β := β) (a := a) (ecc_lt_one hf1)).monotone h1
  have h3 := hD.trans (linked_place (l := l) hf1 hβ ha hs τ (arcOn (ecc f) β a π))
  have h4 := reach_le_of_linked hf hβ ha hs (arcOn_pos he hS pi_pos).le hZ.le h3
  rw [abs_sub_comm, abs_of_nonneg (by linarith)] at h4
  unfold cut; linarith

/-- **Behind the first revolution.** If the ray `A` is longer up to its cut point, every way back to the
start is long enough for both rays. -/
lemma cut_add_cut_le (hb : b ^ 2 = 1 - ecc f) (hb1 : 1 < b) (hb2 : b ≤ 2) (hf : f ≤ 0) (hβ : 0 < cos β)
    (ha : a ∈ Ioo 0 π) (hA : A ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1) (h : 2 * π ≤ swing (ecc f) β a τ)
    (hc : cut (ecc f) β a < cut (ecc f) β A) (hD : Linked f (spot f (sin β) l) (place f β l s a τ) D) :
    cut (ecc f) β a + cut (ecc f) β A ≤ reach (ecc f) β a τ + D := by
  have hf1 : f < 1 := by linarith
  have he := ecc_nonpos hf
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have hS := clairaut_pos hβ ha
  have hSA := clairaut_pos hβ hA
  obtain ⟨y, y', k1, k2, k3, k4, k5⟩ := meets hb hb1 hb2 hβ ha hA hc
  have h1 : y ≤ τ := by
    rw [← (strictMono_swing (e := ecc f) he1 hS).le_iff_le]; linarith
  have h2 := (mono_reach (β := β) (a := a) he1).monotone h1
  have y0 : 0 ≤ y' := by
    rw [← (strictMono_swing (e := ecc f) he1 hSA).le_iff_le, swing_zero, k3]; linarith
  -- The meeting point on both rays
  have e1 : place f β l s a y = place f β l (-s) A y' := by
    unfold place
    rw [k4, k3]
    rcases hs with rfl | rfl
    · exact spot_congr (k := 1) (by push_cast; ring)
    · exact spot_congr (k := -1) (by push_cast; ring)
  have h3 := hD.trans (linked_place (l := l) hf1 hβ ha hs τ y)
  rw [e1] at h3
  have h4 := reach_le_of_linked hf hβ hA (s := -s) (by rcases hs with rfl | rfl <;> simp) y0
    (by rw [k3]; linarith) h3
  rw [abs_sub_comm, abs_of_nonneg (by linarith)] at h4
  linarith

/-- One ray reaches the common point behind its cut point. -/
lemma sides_cut_aux (hb : b ^ 2 = 1 - ecc f) (hb1 : 1 < b) (hb2 : b ≤ 2) (hf : f ≤ 0) (hβ : 0 < cos β)
    (ha₁ : a₁ ∈ Ioo 0 π) (ha₂ : a₂ ∈ Ioo 0 π) (hs₁ : s₁ = 1 ∨ s₁ = -1) (hs₂ : s₂ = 1 ∨ s₂ = -1)
    (h₁ : 0 ≤ τ₁) (h : place f β l s₁ a₁ τ₁ = place f β l s₂ a₂ τ₂) (h2 : π ≤ swing (ecc f) β a₂ τ₂) :
    cut (ecc f) β a₁ + cut (ecc f) β a₂ ≤ reach (ecc f) β a₁ τ₁ + reach (ecc f) β a₂ τ₂ := by
  have hf1 : f < 1 := by linarith
  have he := ecc_nonpos hf
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have S₁ := clairaut_pos hβ ha₁
  have S₂ := clairaut_pos hβ ha₂
  have hD := linked_start (l := l) hf1 hβ ha₁ hs₁ h₁
  rw [h] at hD
  have far : ∀ {a τ : ℝ}, a ∈ Ioo 0 π → π ≤ swing (ecc f) β a τ → cut (ecc f) β a ≤ reach (ecc f) β a τ :=
    fun {a τ} ha h => (mono_reach he1).monotone (by
      rw [← (strictMono_swing (e := ecc f) he1 (clairaut_pos hβ ha)).le_iff_le,
        swing_arcOn he (clairaut_pos hβ ha)]; exact h)
  rcases le_or_gt π (swing (ecc f) β a₁ τ₁) with h1 | h1
  · exact add_le_add (far ha₁ h1) (far ha₂ h2)
  rcases le_or_gt (cut (ecc f) β a₁) (cut (ecc f) β a₂) with hc | hc
  · linarith [two_cut_le hf hβ ha₂ hs₂ h2 hD]
  rcases le_or_gt (2 * π) (swing (ecc f) β a₂ τ₂) with h3 | h3
  · linarith [cut_add_cut_le hb hb1 hb2 hf hβ ha₂ ha₁ hs₂ h3 hc hD]
  -- The point is the meeting point of both rays
  obtain ⟨hz, k, hk⟩ := (spot_eq_iff hf1 (height_sq hβ ha₁)).1 h
  have x0 : 0 ≤ swing (ecc f) β a₁ τ₁ := by
    have := (strictMono_swing (e := ecc f) he1 S₁).monotone h₁
    rwa [swing_zero] at this
  have key : swing (ecc f) β a₁ τ₁ = 2 * π - swing (ecc f) β a₂ τ₂ := by
    have hk' : s₁ * swing (ecc f) β a₁ τ₁ = s₂ * swing (ecc f) β a₂ τ₂ + 2 * π * k := by linarith
    rcases hs₁ with rfl | rfl <;> rcases hs₂ with rfl | rfl
    · have k1 : (-1 : ℝ) < k := by by_contra hcon; push Not at hcon; nlinarith
      have k2 : (k : ℝ) < 0 := by by_contra hcon; push Not at hcon; nlinarith
      have k3 : -1 < k := by exact_mod_cast k1
      have k4 : k < 0 := by exact_mod_cast k2
      omega
    · have k1 : (0 : ℝ) < k := by by_contra hcon; push Not at hcon; nlinarith
      have k2 : (k : ℝ) < 2 := by by_contra hcon; push Not at hcon; nlinarith
      have k3 : 0 < k := by exact_mod_cast k1
      have k4 : k < 2 := by exact_mod_cast k2
      obtain rfl : k = 1 := by omega
      push_cast at hk'; linarith
    · have k1 : (-2 : ℝ) < k := by by_contra hcon; push Not at hcon; nlinarith
      have k2 : (k : ℝ) < 0 := by by_contra hcon; push Not at hcon; nlinarith
      have k3 : -2 < k := by exact_mod_cast k1
      have k4 : k < 0 := by exact_mod_cast k2
      obtain rfl : k = -1 := by omega
      push_cast at hk'; linarith
    · have k1 : (0 : ℝ) < k := by by_contra hcon; push Not at hcon; nlinarith
      have k2 : (k : ℝ) < 1 := by by_contra hcon; push Not at hcon; nlinarith
      have k3 : 0 < k := by exact_mod_cast k1
      have k4 : k < 1 := by exact_mod_cast k2
      omega
  linarith [meets_at hb hb1 hb2 hβ ha₂ ha₁ hc (by linarith) h3 key hz]

/-- **Two rays to a common point.** If two different rays from a point reach a common point, their lengths
are together at least as long as the lengths up to both cut points. -/
theorem sides_cut (hb : b ^ 2 = 1 - ecc f) (hb1 : 1 < b) (hb2 : b ≤ 2) (hf : f ≤ 0) (hβ : 0 < cos β)
    (ha₁ : a₁ ∈ Ioo 0 π) (ha₂ : a₂ ∈ Ioo 0 π) (hs₁ : s₁ = 1 ∨ s₁ = -1) (hs₂ : s₂ = 1 ∨ s₂ = -1)
    (h₁ : 0 ≤ τ₁) (h₂ : 0 ≤ τ₂) (hne : ¬(s₁ = s₂ ∧ a₁ = a₂)) (h0 : ¬(τ₁ = 0 ∧ τ₂ = 0))
    (h : place f β l s₁ a₁ τ₁ = place f β l s₂ a₂ τ₂) :
    cut (ecc f) β a₁ + cut (ecc f) β a₂ ≤ reach (ecc f) β a₁ τ₁ + reach (ecc f) β a₂ τ₂ := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have S₁ := clairaut_pos hβ ha₁
  have S₂ := clairaut_pos hβ ha₂
  rcases le_or_gt π (swing (ecc f) β a₂ τ₂) with h2 | h2
  · exact sides_cut_aux hb hb1 hb2 hf hβ ha₁ ha₂ hs₁ hs₂ h₁ h h2
  rcases le_or_gt π (swing (ecc f) β a₁ τ₁) with h1 | h1
  · linarith [sides_cut_aux hb hb1 hb2 hf hβ ha₂ ha₁ hs₂ hs₁ h₂ h.symm h1]
  -- Before both cut points the rays do not meet
  exfalso
  obtain ⟨hz, k, hk⟩ := (spot_eq_iff hf1 (height_sq hβ ha₁)).1 h
  have mono₁ := strictMono_swing (e := ecc f) he1 S₁
  have mono₂ := strictMono_swing (e := ecc f) he1 S₂
  have x₁ : 0 ≤ swing (ecc f) β a₁ τ₁ := by have := mono₁.monotone h₁; rwa [swing_zero] at this
  have x₂ : 0 ≤ swing (ecc f) β a₂ τ₂ := by have := mono₂.monotone h₂; rwa [swing_zero] at this
  have hk' : s₁ * swing (ecc f) β a₁ τ₁ = s₂ * swing (ecc f) β a₂ τ₂ + 2 * π * k := by linarith
  have k0 : k = 0 := by
    have k1 : (-1 : ℝ) < k := by
      by_contra hcon; push Not at hcon
      rcases hs₁ with rfl | rfl <;> rcases hs₂ with rfl | rfl <;> nlinarith
    have k2 : (k : ℝ) < 1 := by
      by_contra hcon; push Not at hcon
      rcases hs₁ with rfl | rfl <;> rcases hs₂ with rfl | rfl <;> nlinarith
    have k3 : -1 < k := by exact_mod_cast k1
    have k4 : k < 1 := by exact_mod_cast k2
    omega
  rw [k0, Int.cast_zero, mul_zero, add_zero] at hk'
  have same : swing (ecc f) β a₁ τ₁ = swing (ecc f) β a₂ τ₂ := by
    rcases hs₁ with rfl | rfl <;> rcases hs₂ with rfl | rfl <;> linarith
  rcases x₁.eq_or_lt with h3 | h3
  · refine h0 ⟨mono₁.injective (by rw [← h3, swing_zero]), mono₂.injective (by rw [← same, ← h3, swing_zero])⟩
  · obtain ⟨h4, h5⟩ := azimuth_unique he hβ ha₁ ha₂ h3 h1.le same.symm.symm hz
    refine hne ⟨?_, h4⟩
    rw [← same] at hk'
    exact mul_right_cancel₀ h3.ne' hk'

end lengths

end Crossings
