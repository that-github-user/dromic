import Crossings.CloseRays
import Crossings.Prolate

/-!
# The smallest length to a cut point

On a prolate ellipsoid with `-1 ≤ f < 0` every geodesic is a shortest path up to the length `2 * up e z`, the
length of the way over a pole from the reduced latitude `z` to the same latitude. No larger number has this
property. Two different crossings of two geodesics are therefore never closer to each other than twice this
length, and this bound is the best one, too.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### Rays -/

section rays

variable {e f β a x z l c : ℝ}

/-- If a ray does not ascend at its cut point, then no ray that starts farther to the north does. -/
lemma dip_nonpos (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : dip e β a ≤ 0)
    (hx : x ∈ Ioo 0 a) : dip e β x ≤ 0 := by
  have hpi := pi_pos
  have hx' : x ∈ Ioo 0 π := ⟨hx.1, hx.2.trans ha.2⟩
  rcases h.lt_or_eq with h1 | h1
  · exact (dip_inherit he he3 hβ hx' ha hx.2.le h1).le
  have hS := clairaut_pos hβ ha
  rcases lt_or_ge (clairaut β a) 1 with h2 | h2
  · -- A little farther to the north the ray descends
    have d := (hasDerivAt_dip he hβ ha).neg
    have r := dip_rate he he3 hβ ha h2 h1
    have ev : ∀ᶠ y in 𝓝[<] a, dip e β y < 0 := by
      have h3 := (hasDerivAt_iff_tendsto_slope.1 (hasDerivAt_dip he hβ ha)).mono_left
        (nhdsWithin_mono a (fun y (hy : y ∈ Iio a) => (ne_of_lt hy : y ≠ a)))
      filter_upwards [h3.eventually (lt_mem_nhds r), self_mem_nhdsWithin] with y hy hy'
      have h4 : y < a := hy'
      rw [slope_def_field, h1, sub_zero, div_pos_iff] at hy
      rcases hy with ⟨_, h5⟩ | ⟨h5, _⟩ <;> linarith
    obtain ⟨y, h3, h4⟩ := (ev.and (Ioo_mem_nhdsLT hx.2)).exists
    exact (dip_inherit he he3 hβ hx' ⟨hx.1.trans h4.1, h4.2.trans ha.2⟩ h4.1.le h3).le
  · -- The equator
    have s1 := sin_le_one a
    have c1 := cos_le_one β
    have s0 := sin_pos_of_pos_of_lt_pi ha.1 ha.2
    unfold clairaut at h2
    have k1 : cos β = 1 := by nlinarith
    have k2 : sin a = 1 := by nlinarith
    have k3 : sin β = 0 := by nlinarith [sin_sq_add_cos_sq β]
    have k4 : a = π / 2 := injOn_cos ⟨ha.1.le, ha.2.le⟩ ⟨by linarith, by linarith⟩ (by
      rw [cos_pi_div_two]; nlinarith [sin_sq_add_cos_sq a])
    have h3 := dip_equator (β := -β) (A := π - x) he he3 (by rwa [cos_neg]) (by rw [sin_neg, k3, neg_zero])
      ⟨by linarith [hx.2], by linarith [hx.1]⟩
    unfold dip at h3 ⊢
    rw [arcOn_reflect, rise'_reflect] at h3
    linarith

/-- As long as the rays do not ascend at their cut points, the cut point is farther away for a ray that
starts farther to the south. -/
lemma cut_le_of_dip (he : e < 0) (he3 : -3 ≤ e) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : dip e β a ≤ 0)
    (hx : x ∈ Ioo 0 a) : cut e β x ≤ cut e β a := by
  have sub : ∀ y ∈ Icc x a, y ∈ Ioo 0 π := fun y hy => ⟨hx.1.trans_le hy.1, hy.2.trans_lt ha.2⟩
  have := le_of_deriv_nonpos (F := fun y => -cut e β y) (F' := fun y => -cut' e β y) hx.2.le
    (fun y hy => (hasDerivAt_cut he.le hβ (sub y hy)).neg.continuousAt.continuousWithinAt)
    (fun y hy => (hasDerivAt_cut he.le hβ (sub y ⟨hy.1.le, hy.2.le⟩)).neg) fun y hy => by
      have hy' := sub y ⟨hy.1.le, hy.2.le⟩
      have hS := clairaut_pos hβ hy'
      have h1 := dip_nonpos he he3 hβ ha h ⟨hx.1.trans hy.1, hy.2⟩
      have h2 := (field_pos_of_swing he hS (arcOn_pos he.le hS pi_pos) (swing_arcOn he.le hS π).le).le
      refine neg_nonpos.2 (mul_nonneg ?_ h2)
      unfold fall; unfold dip at h1
      exact div_nonneg (by linarith) hS.le
  linarith

/-- **The smallest length to a cut point.** No ray reaches its cut point earlier than after the length of the
shortest way over the pole. -/
theorem le_cut (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (ha : a ∈ Ioo 0 π) : 2 * up (ecc f) z ≤ cut (ecc f) β a := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have he3 : -3 ≤ ecc f := by unfold ecc; nlinarith
  wlog hd : dip (ecc f) β a ≤ 0 generalizing β a
  · push Not at hd
    rw [← cut_reflect]
    refine this ⟨by linarith [hβ.2], by linarith [hβ.1]⟩ ⟨by linarith [ha.2], by linarith [ha.1]⟩ ?_
    unfold dip at hd ⊢
    rw [arcOn_reflect, rise'_reflect]; linarith
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have hS := clairaut_pos cβ ha
  by_contra hcon
  push Not at hcon
  -- A place on the meridian between both lengths
  obtain ⟨τ, hτ⟩ := surjective_reach (e := ecc f) (β := β) (α := 0) he.le
    ((cut (ecc f) β a + 2 * up (ecc f) z) / 2)
  have m0 := mono_reach (β := β) (a := 0) he1
  have hc : 0 < cut (ecc f) β a := by
    have := mono_reach (β := β) (a := a) he1 (arcOn_pos (e := ecc f) he.le hS pi_pos)
    rwa [reach_zero] at this
  have τ0 : 0 < τ := by rw [← m0.lt_iff_lt, reach_zero, hτ]; linarith
  have pos : ∀ t ∈ Ioc 0 τ, 0 < off (ecc f) β 0 t := fun t ht => by
    by_contra h1
    push Not at h1
    linarith [le_reach_of_off he hz h0 hβ ht.1 h1, m0.monotone ht.2]
  have t1 : Tendsto (fun α => reach (ecc f) β α τ) (𝓝[>] 0) (𝓝 (reach (ecc f) β 0 τ)) :=
    ((continuous_reach_pair.comp (continuous_id.prodMk continuous_const)).tendsto 0).mono_left
      nhdsWithin_le_nhds
  obtain ⟨α, a1, a2, a3⟩ := ((swing_le_of_off hf hβ τ0 pos).and
    ((t1.eventually (lt_mem_nhds (show cut (ecc f) β a < _ by rw [hτ]; linarith))).and
      (Ioo_mem_nhdsGT ha.1))).exists
  have hα : α ∈ Ioo 0 π := ⟨a3.1, a3.2.trans ha.2⟩
  have hSα := clairaut_pos cβ hα
  have h2 : τ ≤ arcOn (ecc f) β α π := by
    rw [← (strictMono_swing (e := ecc f) he1 hSα).le_iff_le, swing_arcOn he.le hSα]; exact a1
  have h3 := (mono_reach (β := β) (a := α) he1).monotone h2
  have h4 := cut_le_of_dip he he3 cβ ha hd a3
  unfold cut at h4 a2
  linarith

/-- The points of a ray on the plane of the meridian of its start. -/
lemma sin_swing_eq_zero {s τ : ℝ} (hf : f < 1) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (hs : s = 1 ∨ s = -1)
    (hp : place f β l s a τ = pt f x l) : sin (swing (ecc f) β a τ) = 0 ∧ sin x = rise β a τ ∧
      √(1 - rise β a τ ^ 2) * cos (swing (ecc f) β a τ) = cos x := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have hr : 0 < √(1 - rise β a τ ^ 2) := sqrt_pos.2 (by linarith [height_sq (τ := τ) hβ ha])
  have hz : (1 - f) * rise β a τ = (1 - f) * sin x := congrFun (congrArg (·.ofLp) hp) 2
  have k0 := congrFun (congrArg (·.ofLp) hp) 0
  have k1 := congrFun (congrArg (·.ofLp) hp) 1
  change √(1 - rise β a τ ^ 2) * cos (l + s * swing (ecc f) β a τ) = cos x * cos l at k0
  change √(1 - rise β a τ ^ 2) * sin (l + s * swing (ecc f) β a τ) = cos x * sin l at k1
  rw [cos_add] at k0
  rw [sin_add] at k1
  have k2 := sin_sq_add_cos_sq l
  have c0 : √(1 - rise β a τ ^ 2) * cos (s * swing (ecc f) β a τ) = cos x := by
    linear_combination cos l * k0 + sin l * k1 - (√(1 - rise β a τ ^ 2) *
      cos (s * swing (ecc f) β a τ) - cos x) * k2
  have c1 : √(1 - rise β a τ ^ 2) * sin (s * swing (ecc f) β a τ) = 0 := by
    linear_combination -sin l * k0 + cos l * k1 - (√(1 - rise β a τ ^ 2) *
      sin (s * swing (ecc f) β a τ)) * k2
  have c2 := (mul_eq_zero.1 c1).resolve_left hr.ne'
  refine ⟨?_, (mul_left_cancel₀ h1f hz).symm, ?_⟩
  · rcases hs with rfl | rfl
    · rwa [one_mul] at c2
    · rwa [neg_one_mul, sin_neg, neg_eq_zero] at c2
  · rcases hs with rfl | rfl
    · rwa [one_mul] at c0
    · rwa [neg_one_mul, cos_neg] at c0

/-- Two points on the same closed meridian. -/
lemma arcs_of_pt (hf : f < 1) (h : pt f x l = pt f z l) : ∃ k : ℤ, x = z + 2 * π * k := by
  have h1f : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  have k0 : cos x * cos l = cos z * cos l := congrFun (congrArg (·.ofLp) h) 0
  have k1 : cos x * sin l = cos z * sin l := congrFun (congrArg (·.ofLp) h) 1
  have k2 : (1 - f) * sin x = (1 - f) * sin z := congrFun (congrArg (·.ofLp) h) 2
  have k3 := sin_sq_add_cos_sq l
  exact angles_eq one_pos (by linear_combination cos l * k0 + sin l * k1 - (cos x - cos z) * k3)
    (by rw [mul_left_cancel₀ h1f k2])

/-- A part of the meridian of the start as a difference. -/
lemma reach_north_sub (β t : ℝ) : reach e β 0 t = up e β - up e (β + t) := by
  unfold reach up
  simp only [vel_north]
  rw [integral_north (h := mer e)]
  linarith [intervalIntegral.integral_add_adjacent_intervals
    ((continuous_mer (e := e)).intervalIntegrable (μ := MeasureTheory.volume) β (β + t))
    (continuous_mer.intervalIntegrable (β + t) (π / 2))]

lemma up_pi_sub (x : ℝ) : up e (π - x) = -up e x := by
  have h1 := reach_north (e := e) 0 x
  rw [reach_north_sub, show 0 + (π - x - 0) = π - x by ring] at h1
  linarith

/-- One turn around the closed meridian. -/
lemma up_add_two_pi (x : ℝ) : up e (x + 2 * π) = up e x - 4 * up e 0 := by
  have h1 := up_pi_sub (e := e) (-(x + π))
  have h2 := up_neg (e := e) (x + π)
  have h3 := up_pi_sub (e := e) (-x)
  have h4 := up_neg (e := e) x
  rw [show π - -(x + π) = x + 2 * π by ring] at h1
  rw [show π - -x = x + π by ring] at h3
  linarith

/-- A shortest path from a given start. -/
lemma exists_shortest_from (hf : f ≤ 0) {X Y : Space} (hX : X ∈ ellipsoid f) (hY : Y ∈ ellipsoid f) :
    ∃ (g : Geodesic) (w s τ : ℝ), (s = 1 ∨ s = -1) ∧ 0 ≤ τ ∧ g.point f w = X ∧ g.point f (w + s * τ) = Y ∧
      ∀ L, Linked f X Y L → s * (g.length f (w + s * τ) - g.length f w) ≤ L := by
  obtain ⟨g, u, v, huv, hp, hl⟩ := exists_shortest_arc hf hX hY
  rcases hp with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · refine ⟨g, u, 1, v - u, Or.inl rfl, by linarith, h1, by rw [← h2]; congr 1; ring, fun L hL => ?_⟩
    rw [show u + 1 * (v - u) = v by ring]; linarith [hl L hL]
  · refine ⟨g, v, -1, v - u, Or.inr rfl, by linarith, h2, by rw [← h1]; congr 1; ring, fun L hL => ?_⟩
    rw [show v + -1 * (v - u) = u by ring]; linarith [hl L hL]

/-- **The meridian** to the north is a shortest path up to this length, too. -/
theorem north_of_le (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (hc : 0 ≤ c) (h : reach (ecc f) β 0 c ≤ 2 * up (ecc f) z) :
    North f β l c := by
  intro D hD
  have hf1 : f < 1 := by linarith
  have h1f : (1 - f) ≠ 0 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
  have anti := strictAnti_up (e := ecc f) he1
  have m0 := mono_reach (β := β) (a := 0) he1
  have hz1 := anti hz.1
  have hz2 : 0 < up (ecc f) z := by
    have := anti hz.2
    rwa [show up (ecc f) (π / 2) = 0 from intervalIntegral.integral_same] at this
  have mem : ∀ x, pt f x l ∈ ellipsoid f := fun x => by rw [← start_eq_pt]; exact ray_mem hf1 _ _
  -- One turn is too long
  have turn : c < 2 * π := by
    rw [← m0.lt_iff_lt, reach_north_sub β (2 * π), up_add_two_pi]; linarith
  obtain ⟨g, w, s, τ, hs, hτ, hX, hY, hl⟩ := exists_shortest_from hf.le (mem β) (mem (β + c))
  refine le_trans ?_ (hl D hD)
  rcases g.S_nonneg.eq_or_lt with hS | hS
  · -- The shortest path is a part of the meridian
    obtain ⟨ν, hν, k⟩ := g.exists_meridian_side hf1 hS.symm w hs cβ hX
    rw [(k τ).2]
    have h1 := (k τ).1.symm.trans hY
    rcases hν with rfl | rfl
    · rw [one_mul] at h1 ⊢
      obtain ⟨n, hn⟩ := arcs_of_pt hf1 h1
      refine m0.monotone ?_
      by_contra hcon
      push Not at hcon
      have n1 : (n : ℝ) < 0 := by
        by_contra h2; push Not at h2
        have := mul_nonneg (show 0 ≤ 2 * π by linarith) h2
        linarith
      have n2 : (n : ℝ) ≤ -1 := by exact_mod_cast (show n ≤ -1 by have : n < 0 := by exact_mod_cast n1
                                                                  omega)
      nlinarith
    · -- The other way around the closed meridian
      obtain ⟨n, hn⟩ := arcs_of_pt hf1 h1
      rw [neg_one_mul, reach_north_sub (-β) τ, show -β + τ = -(β + -1 * τ) by ring, up_neg, up_neg, hn]
      rw [reach_north_sub] at h ⊢
      rcases le_or_gt 0 n with h2 | h2
      · have n1 : (0 : ℝ) ≤ n := by exact_mod_cast h2
        have h3 : c ≤ 0 := by nlinarith
        have h4 : c = 0 := le_antisymm h3 hc
        have h5 := anti.antitone (show β + -1 * τ ≤ β by linarith)
        rw [h4, add_zero]
        rw [hn, h4, add_zero] at h5
        linarith
      · have n1 : (n : ℝ) ≤ -1 := by exact_mod_cast (show n ≤ -1 by omega)
        have h3 := anti.antitone (show β + c + 2 * π * n ≤ β + c - 2 * π by nlinarith)
        have h4 := up_add_two_pi (e := ecc f) (β + c - 2 * π)
        rw [show β + c - 2 * π + 2 * π = β + c by ring] at h4
        linarith
  · -- The shortest path leaves the meridian
    obtain ⟨a, ha, -, k⟩ := g.exists_side hf1 hS w hs cβ (by rw [hX, pt_eq_spot cβ.le])
    rw [(k τ).2.1]
    have hSa := clairaut_pos cβ ha
    have mono := strictMono_swing (e := ecc f) (β := β) (α := a) he1 hSa
    obtain ⟨c1, c2, c3⟩ := sin_swing_eq_zero hf1 cβ ha hs ((k τ).1.symm.trans hY)
    obtain ⟨n, hn⟩ := sin_eq_zero_iff.1 c1
    have x0 : 0 ≤ swing (ecc f) β a τ := by have := mono.monotone hτ; rwa [swing_zero] at this
    rcases lt_or_ge 0 n with h2 | h2
    · have n1 : (1 : ℝ) ≤ n := by exact_mod_cast h2
      refine h.trans ((le_cut hf0 hf hz h0 hβ ha).trans ((mono_reach he1).monotone ?_))
      rw [← mono.le_iff_le, swing_arcOn he.le hSa, ← hn]
      nlinarith
    · have n1 : (n : ℝ) ≤ 0 := by exact_mod_cast h2
      have h3 : swing (ecc f) β a τ = 0 := le_antisymm (by rw [← hn]; nlinarith) x0
      have h4 : τ = 0 := mono.injective (by rw [h3, swing_zero])
      have h5 : c = 0 := by
        have h6 := hY.symm.trans (show g.point f (w + s * τ) = pt f β l by rw [h4, mul_zero, add_zero, hX])
        obtain ⟨m, hm⟩ := arcs_of_pt hf1 h6
        have h7 : c = 2 * π * m := by linarith
        have m1 : (0 : ℝ) ≤ m := by
          by_contra hcon; push Not at hcon; nlinarith
        have m2 : (m : ℝ) < 1 := by
          by_contra hcon; push Not at hcon; nlinarith
        have m3 : 0 ≤ m := by exact_mod_cast m1
        have m4 : m < 1 := by exact_mod_cast m2
        obtain rfl : m = 0 := by omega
        rw [h7]; simp
      rw [h4, h5, reach_zero, reach_zero]

/-- The same in both directions. -/
lemma meridian_of_le {ν : ℝ} (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0)
    (hβ : β ∈ Ioo (-(π / 2)) (π / 2)) (hν : ν = 1 ∨ ν = -1) (hc : 0 ≤ c)
    (h : reach (ecc f) (ν * β) 0 c ≤ 2 * up (ecc f) z) {D : ℝ}
    (hD : Linked f (pt f β l) (pt f (β + ν * c) l) D) : reach (ecc f) (ν * β) 0 c ≤ D := by
  rcases hν with rfl | rfl
  · simp only [one_mul] at h hD ⊢
    exact north_of_le hf0 hf hz h0 hβ hc h D hD
  · simp only [neg_one_mul] at h hD ⊢
    refine north_of_le (l := l) hf0 hf hz h0 (β := -β) ⟨by linarith [hβ.2], by linarith [hβ.1]⟩ hc h D ?_
    have := hD.mir
    rwa [mir_pt, mir_pt, show -(β + -c) = -β + c by ring] at this

end rays

/-! ### Geodesics -/

section geodesics

variable {f z u v : ℝ} {g : Geodesic}

lemma length_meridian (hS : g.S = 0) (σ : ℝ) : g.length f σ = up (ecc f) 0 - up (ecc f) σ := by
  unfold Geodesic.length len up
  have h1 : ww (ecc f) g.C = mer (ecc f) := by
    funext t; rw [C_of_meridian hS]; unfold ww dd mer
    congr 1; linear_combination ecc f * sin_sq_add_cos_sq t
  rw [h1]
  linarith [intervalIntegral.integral_add_adjacent_intervals
    ((continuous_mer (e := ecc f)).intervalIntegrable (μ := MeasureTheory.volume) 0 σ)
    (continuous_mer.intervalIntegrable σ (π / 2))]

/-- **Every geodesic is a shortest path up to the length `2 * up e z`**, in every direction and from every
point. -/
theorem isShortest_of_length_le (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2))
    (h0 : share (ecc f) z = 0) (h : |g.length f v - g.length f u| ≤ 2 * up (ecc f) z) :
    IsShortest f g u v := by
  have hf1 : f < 1 := by linarith
  have he : ecc f < 0 := by unfold ecc; nlinarith
  have he1 := ecc_lt_one hf1
  have hpi := pi_pos
  -- From a start that is not a pole
  have key : ∀ {u v : ℝ}, 0 < g.point f u 0 ^ 2 + g.point f u 1 ^ 2 →
      |g.length f v - g.length f u| ≤ 2 * up (ecc f) z → IsShortest f g u v := by
    intro u v hu h
    obtain ⟨β, hβ, l, hl⟩ := exists_place hf1 (g.point_mem hf1 u) hu
    have cβ : 0 < cos β := cos_pos_of_mem_Ioo hβ
    obtain ⟨s, hs, hs0⟩ : ∃ s : ℝ, (s = 1 ∨ s = -1) ∧ 0 ≤ s * (v - u) := by
      rcases le_total u v with h1 | h1
      · exact ⟨1, Or.inl rfl, by linarith⟩
      · exact ⟨-1, Or.inr rfl, by linarith⟩
    rw [← signed_length hf1 g hs hs0] at h
    intro D hD
    rw [← signed_length hf1 g hs hs0]
    rw [hl] at hD
    rcases g.S_nonneg.eq_or_lt with hS | hS
    · obtain ⟨ν, hν, k⟩ := g.exists_meridian_side hf1 hS.symm u hs cβ hl
      have kv := k (s * (v - u))
      rw [arc_eq hs] at kv
      rw [kv.2] at h ⊢
      rw [kv.1] at hD
      exact meridian_of_le hf0 hf hz h0 hβ hν hs0 h hD
    · obtain ⟨a, ha, -, k⟩ := g.exists_side hf1 hS u hs cβ (by rw [hl, pt_eq_spot cβ.le])
      have kv := k (s * (v - u))
      rw [arc_eq hs] at kv
      have hSa := clairaut_pos cβ ha
      rw [kv.2.1] at h ⊢
      rw [kv.1, pt_eq_spot cβ.le] at hD
      refine reach_le_of_linked hf.le cβ ha hs hs0 ?_ hD
      rw [← swing_arcOn (e := ecc f) he.le hSa π]
      refine (strictMono_swing (e := ecc f) he1 hSa).monotone ?_
      rw [← (mono_reach (β := β) (a := a) he1).le_iff_le]
      exact h.trans (le_cut hf0 hf hz h0 hβ ha)
  by_cases hu : 0 < g.point f u 0 ^ 2 + g.point f u 1 ^ 2
  · exact key hu h
  by_cases hv : 0 < g.point f v 0 ^ 2 + g.point f v 1 ^ 2
  · exact (key hv (by rwa [abs_sub_comm])).symm
  -- Both ends are poles
  rw [radius_sq] at hu hv
  have hS : g.S = 0 := by
    by_contra hne
    exact hu (dd_pos g.circle (g.S_nonneg.lt_of_ne (Ne.symm hne)))
  have pole : ∀ {x}, ¬0 < dd g.C x → cos x = 0 := fun {x} hx => by
    rw [dd_eq' g.circle, hS] at hx
    by_contra hne
    exact hx (by positivity)
  obtain ⟨m, hm, -⟩ := exists_half_turns (pole hu) (pole hv)
  have anti := strictAnti_up (e := ecc f) he1
  have h1 : g.length f v - g.length f u = m * (2 * up (ecc f) 0) := by
    have h2 := len_shift (e := ecc f) (C := g.C) m u
    have h3 : half (ecc f) g.C = 2 * up (ecc f) 0 := by
      have h4 := length_meridian (f := f) hS π
      have h5 := up_pi_sub (e := ecc f) 0
      rw [sub_zero] at h5
      rw [h5] at h4
      unfold Geodesic.length at h4
      unfold half; rw [h4]; ring
    unfold Geodesic.length
    rw [hm, h2, h3]; ring
  have z1 := anti hz.1
  have z2 : 0 < up (ecc f) 0 := by
    have := anti (show (0 : ℝ) < π / 2 by linarith)
    rwa [show up (ecc f) (π / 2) = 0 from intervalIntegral.integral_same] at this
  have m0 : m = 0 := by
    by_contra hne
    have h2 : (1 : ℝ) ≤ |(m : ℝ)| := by exact_mod_cast Int.one_le_abs hne
    rw [h1, abs_mul, abs_of_pos (show 0 < 2 * up (ecc f) 0 by linarith)] at h
    nlinarith
  intro D hD
  rw [h1, m0]; simpa using hD.1

/-! ### Crossings -/

variable {g₁ g₂ : Geodesic}

/-- A place on a geodesic at a given length from another one. -/
lemma exists_at_length (hf : f ≤ 0) (g : Geodesic) (q r : ℝ) {c : ℝ} (hc : 0 ≤ c) :
    ∃ x, 0 ≤ (x - q) * (r - q) ∧ |g.length f x - g.length f q| = c := by
  have mono := strictMono_length (f := f) (by linarith) g
  have surj : Function.Surjective (g.length f) := fun y => by
    obtain ⟨x, hx⟩ := surjective_reach (e := ecc f) (β := 0) (α := g.azi) (ecc_nonpos hf) y
    exact ⟨x, by rw [g.length_eq_reach]; exact hx⟩
  rcases le_total q r with h | h
  · obtain ⟨x, hx⟩ := surj (g.length f q + c)
    have h1 : q ≤ x := mono.le_iff_le.1 (by linarith)
    exact ⟨x, mul_nonneg (by linarith) (by linarith), by rw [hx, add_sub_cancel_left, abs_of_nonneg hc]⟩
  · obtain ⟨x, hx⟩ := surj (g.length f q - c)
    have h1 : x ≤ q := mono.le_iff_le.1 (by linarith)
    exact ⟨x, mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith), by
      rw [hx, sub_sub_cancel_left, abs_neg, abs_of_nonneg hc]⟩

/-- **Spacing.** Two different crossings are never closer to each other than twice the smallest length to a
cut point. -/
theorem spacing_prolate (hf0 : -1 ≤ f) (hf : f < 0) (hz : z ∈ Ioo 0 (π / 2)) (h0 : share (ecc f) z = 0)
    (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ} (hQ : g₁.point f q₁ = g₂.point f q₂)
    (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    2 * (2 * up (ecc f) z) ≤ |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have pos : 0 ≤ 2 * up (ecc f) z := by
    have := strictAnti_up (e := ecc f) (ecc_lt_one (by linarith)) hz.2
    rw [show up (ecc f) (π / 2) = 0 from intervalIntegral.integral_same] at this
    linarith
  obtain ⟨c₁, d₁, e₁⟩ := exists_at_length hf.le g₁ q₁ r₁ pos
  obtain ⟨c₂, d₂, e₂⟩ := exists_at_length hf.le g₂ q₂ r₂ pos
  have := distance_prolate hf0 hf hne hQ hR hQR d₁ d₂ (isShortest_of_length_le hf0 hf hz h0 e₁.le)
    (isShortest_of_length_le hf0 hf hz h0 e₂.le)
  rw [e₁, e₂] at this
  linarith

end geodesics

end Crossings
