import Crossings.Reach

/-!
# Turning a geodesic

A geodesic from the point `Q` to the east meets the shortest paths from `Q` to the west after its
longitude has changed by more than `π`. This file follows the meeting point while the geodesic turns about
`Q`, and it proves the inequality between the lengths up to the meeting point and up to the cut points.
-/

open Real Set Filter Topology

namespace Crossings

/-! ### The shortest path to a point of another ray -/

section mate

variable {e β a τ : ℝ}

/-- The azimuth and the arc of the ray that leads to the point with the change `μ` of the longitude
and with the height `ζ`. -/
noncomputable def west (e β μ ζ : ℝ) : ℝ × ℝ :=
  Classical.epsilon fun p : ℝ × ℝ => p.1 ∈ Ioo 0 π ∧ swing e β p.1 p.2 = μ ∧ rise β p.1 p.2 = ζ

/-- The azimuth and the arc of the shortest path to the west that leads to the point of the ray `a` at the
arc `τ`. -/
noncomputable def mate (e β a τ : ℝ) : ℝ × ℝ := west e β (2 * π - swing e β a τ) (rise β a τ)

lemma west_eq (he : e < 0) (hβ : 0 < cos β) {A R : ℝ} (hA : A ∈ Ioo 0 π) (h0 : 0 < swing e β A R)
    (h1 : swing e β A R ≤ π) : west e β (swing e β A R) (rise β A R) = (A, R) := by
  have h2 : ∃ p : ℝ × ℝ, p.1 ∈ Ioo 0 π ∧ swing e β p.1 p.2 = swing e β A R ∧ rise β p.1 p.2 = rise β A R :=
    ⟨(A, R), hA, rfl, rfl⟩
  obtain ⟨k1, k2, k3⟩ := Classical.epsilon_spec h2
  obtain ⟨e1, e2⟩ := azimuth_unique he hβ k1 hA (by rw [k2]; exact h0) (by rw [k2]; exact h1) k2 k3
  exact Prod.ext e1 e2

/-- At the cut point the shortest path to the west is the mirror image. -/
lemma mate_start (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h : swing e β a τ = π) :
    mate e β a τ = (a, τ) := by
  unfold mate
  rw [h, show 2 * π - π = π by ring, ← h]
  exact west_eq he hβ ha (by rw [h]; exact pi_pos) h.le

lemma mate_spec (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h1 : π ≤ swing e β a τ)
    (h2 : swing e β a τ < 2 * π) : (mate e β a τ).1 ∈ Ioo 0 π ∧
      swing e β (mate e β a τ).1 (mate e β a τ).2 = 2 * π - swing e β a τ ∧
      rise β (mate e β a τ).1 (mate e β a τ).2 = rise β a τ := by
  rcases h1.eq_or_lt with h | h
  · rw [mate_start he hβ ha h.symm]
    exact ⟨ha, by simp only; linarith, rfl⟩
  · have hS := clairaut_pos hβ ha
    have hd := rad_pos (τ := τ) hS
    have h3 : |rise β a τ| < 1 := by
      rw [← sq_lt_one_iff_abs_lt_one]; unfold rad at hd; linarith
    obtain ⟨A, hA, hr⟩ := exists_azimuth_to he (μ := 2 * π - swing e β a τ) hβ (by linarith) (by linarith)
      (abs_lt.1 h3).1 (abs_lt.1 h3).2
    exact Classical.epsilon_spec (p := fun p : ℝ × ℝ => p.1 ∈ Ioo 0 π ∧ swing e β p.1 p.2 =
      2 * π - swing e β a τ ∧ rise β p.1 p.2 = rise β a τ)
      ⟨(A, arcOn e β A _), hA, swing_arcOn he.le (clairaut_pos hβ hA) _, hr⟩

/-- The determinant of the coordinates is the distance between neighboring geodesics. -/
lemma jacobian (hS : 0 < clairaut β a) : tilt e β a τ * rise' β a τ -
    pace e β a τ * -(sin τ * clairaut β a) = field e β a τ := by
  have hd := rad_pos (τ := τ) hS
  have hr := rad_eq (β := β) (α := a) (τ := τ)
  unfold tilt pace field
  field_simp
  linear_combination (-(vel e β a τ * sin τ)) * hr

/-- The set of all points with a change of the longitude of at most `π`. -/
def nearSide (e β : ℝ) : Set (ℝ × ℝ) := {p | p.1 ∈ Ioo 0 π ∧ 0 < swing e β p.1 p.2 ∧ swing e β p.1 p.2 ≤ π}

lemma mate_mem (he : e < 0) (hβ : 0 < cos β) (ha : a ∈ Ioo 0 π) (h1 : π ≤ swing e β a τ)
    (h2 : swing e β a τ < 2 * π) : mate e β a τ ∈ nearSide e β := by
  obtain ⟨k1, k2, _⟩ := mate_spec he hβ ha h1 h2
  exact ⟨k1, by rw [k2]; linarith, by rw [k2]; linarith⟩

lemma field_pos_of_near (he : e < 0) (hβ : 0 < cos β) {p : ℝ × ℝ} (hp : p ∈ nearSide e β) :
    0 < p.2 ∧ 0 < field e β p.1 p.2 := by
  have hS := clairaut_pos hβ hp.1
  have h1 : 0 < p.2 := by
    rw [← (strictMono_swing (e := e) (by linarith) hS).lt_iff_lt, swing_zero]; exact hp.2.1
  exact ⟨h1, field_pos_of_swing he hS h1 hp.2.2⟩

lemma continuousAt_swing (he : e < 1) (hβ : 0 < cos β) {p : ℝ × ℝ} (h : p.1 ∈ Ioo 0 π) :
    ContinuousAt (fun p : ℝ × ℝ => swing e β p.1 p.2) p :=
  (strict_swing he hβ h).continuousAt

/-- The mate depends continuously on the point. -/
lemma mate_tendsto (he : e < 0) (hβ : 0 < cos β) {ι : Type*} {l : Filter ι} {P : ι → ℝ × ℝ} {p₀ : ℝ × ℝ}
    (hP : Tendsto P l (𝓝 p₀)) (h0 : p₀.1 ∈ Ioo 0 π) (h1 : π ≤ swing e β p₀.1 p₀.2)
    (h2 : swing e β p₀.1 p₀.2 < 2 * π) (hev : ∀ᶠ i in l, π ≤ swing e β (P i).1 (P i).2) :
    Tendsto (fun i => mate e β (P i).1 (P i).2) l (𝓝 (mate e β p₀.1 p₀.2)) := by
  have he1 : e < 1 := by linarith
  obtain ⟨k1, k2, k3⟩ := mate_spec he hβ h0 h1 h2
  have hm := mate_mem he hβ h0 h1 h2
  have hS := clairaut_pos hβ k1
  have cs := (continuousAt_swing he1 hβ h0).tendsto.comp hP
  have cr := ((continuous_rise (β := β)).tendsto p₀).comp hP
  have ev : ∀ᶠ i in l, (P i).1 ∈ Ioo 0 π ∧ π ≤ swing e β (P i).1 (P i).2 ∧
      swing e β (P i).1 (P i).2 < 2 * π := by
    filter_upwards [hP.eventually (near_azimuth h0), hev, cs.eventually (gt_mem_nhds h2)] with i i1 i2 i3
    exact ⟨i1, i2, i3⟩
  refine inverse_tendsto (strict_swing he1 hβ k1) (strict_rise _) (by
      rw [jacobian hS]; exact (field_pos_of_near he hβ hm).2.ne') (N := {p | p.1 ∈ Ioo 0 π})
    (U := nearSide e β) (near_azimuth k1) (fun p hp p' hp' h1 h2 => by
      obtain ⟨e1, e2⟩ := azimuth_unique he hβ hp.1 hp' hp.2.1 hp.2.2 h1 h2
      exact Prod.ext e1 e2) (ev.mono fun i hi => mate_mem he hβ hi.1 hi.2.1 hi.2.2) ?_ ?_
  · rw [k2]
    refine (cs.const_sub (2 * π)).congr' (ev.mono fun i hi => ?_)
    exact (mate_spec he hβ hi.1 hi.2.1 hi.2.2).2.1.symm
  · rw [k3]
    refine cr.congr' (ev.mono fun i hi => ?_)
    exact (mate_spec he hβ hi.1 hi.2.1 hi.2.2).2.2.symm

/-- The derivatives of the mate. -/
lemma hasDerivAt_mate (he : e < 0) (hβ : 0 < cos β) {a t : ℝ → ℝ} {a' t' u : ℝ} (ha : HasDerivAt a a' u)
    (ht : HasDerivAt t t' u) (h0 : a u ∈ Ioo 0 π) (h1 : π < swing e β (a u) (t u))
    (h2 : swing e β (a u) (t u) < 2 * π) :
    HasDerivAt (fun u => (mate e β (a u) (t u)).1)
      ((rise' β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2 *
          -(tilt e β (a u) (t u) * a' + pace e β (a u) (t u) * t') -
        pace e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2 *
          (rise' β (a u) (t u) * t' - sin (t u) * clairaut β (a u) * a')) /
        field e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2) u ∧
    HasDerivAt (fun u => (mate e β (a u) (t u)).2)
      ((tilt e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2 *
          (rise' β (a u) (t u) * t' - sin (t u) * clairaut β (a u) * a') -
        -(sin (mate e β (a u) (t u)).2 * clairaut β (mate e β (a u) (t u)).1) *
          -(tilt e β (a u) (t u) * a' + pace e β (a u) (t u) * t')) /
        field e β (mate e β (a u) (t u)).1 (mate e β (a u) (t u)).2) u := by
  have he1 : e < 1 := by linarith
  have hP : Tendsto (fun u => (a u, t u)) (𝓝 u) (𝓝 (a u, t u)) :=
    ha.continuousAt.prodMk_nhds ht.continuousAt
  obtain ⟨k1, k2, k3⟩ := mate_spec he hβ h0 h1.le h2
  have hm := mate_mem he hβ h0 h1.le h2
  have hS := clairaut_pos hβ k1
  have cs := (continuousAt_swing (p := (a u, t u)) he1 hβ h0).tendsto.comp hP
  have ev : ∀ᶠ v in 𝓝 u, a v ∈ Ioo 0 π ∧ π < swing e β (a v) (t v) ∧ swing e β (a v) (t v) < 2 * π := by
    filter_upwards [hP.eventually (near_azimuth (p := (a u, t u)) h0), cs.eventually (lt_mem_nhds h1),
      cs.eventually (gt_mem_nhds h2)] with i i1 i2 i3
    exact ⟨i1, i2, i3⟩
  have key := inverse_hasDerivAt (p₀ := mate e β (a u) (t u)) (strict_swing he1 hβ k1) (strict_rise _) (by
      rw [jacobian hS]; exact (field_pos_of_near he hβ hm).2.ne') (N := {p | p.1 ∈ Ioo 0 π})
    (U := nearSide e β) (near_azimuth k1) (fun p hp p' hp' h1 h2 => by
      obtain ⟨e1, e2⟩ := azimuth_unique he hβ hp.1 hp' hp.2.1 hp.2.2 h1 h2
      exact Prod.ext e1 e2) (P := fun u => mate e β (a u) (t u))
    (x := fun u => 2 * π - swing e β (a u) (t u)) (y := fun u => rise β (a u) (t u))
    (ev.mono fun i hi => ⟨mate_mem he hβ hi.1 hi.2.1.le hi.2.2, (mate_spec he hβ hi.1 hi.2.1.le hi.2.2).2⟩) rfl
    ((hasDerivAt_swing he1 hβ ha ht h0).const_sub _) (hasDerivAt_rise ha ht)
  rw [jacobian hS] at key
  exact key

end mate

end Crossings
