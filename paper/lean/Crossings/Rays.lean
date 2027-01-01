import Crossings.Existence

/-!
# Shortest paths have no corners

The geodesics of a prolate ellipsoid, given as curves whose parameter is the length in units of the polar
semi-axis `b = 1 - f`. Any two points are joined by a shortest one, and a path of two geodesics that is a
shortest path has no corner between them.
-/

open Real Set Filter Topology

namespace Crossings

variable {f β l α α' : ℝ}

/-- The geodesic that starts at the reduced latitude `β` and the longitude `l` with the azimuth `α`. The
parameter is the length in units of the polar semi-axis. -/
noncomputable def path (f β l α t : ℝ) : Space := ray f β l α (arcAt (ecc f) β α ((1 - f) * t))

/-- All geodesics with all starts. -/
def paths (f : ℝ) : Set (ℝ → Space) := {γ | ∃ β l α, γ = path f β l α}

section basics

lemma ecc_nonpos (hf : f ≤ 0) : ecc f ≤ 0 := by unfold ecc; nlinarith

lemma path_mem (hf : f < 1) (t : ℝ) : path f β l α t ∈ ellipsoid f := ray_mem hf _ _

lemma path_reach (hf : f ≤ 0) (τ : ℝ) :
    path f β l α (reach (ecc f) β α τ / (1 - f)) = ray f β l α τ := by
  have hb : (1 - f) ≠ 0 := by linarith
  unfold path; rw [mul_div_cancel₀ _ hb, arcAt_reach (ecc_nonpos hf)]

lemma path_congr (h : cos α = cos α') (h' : sin α = sin α') : path f β l α = path f β l α' := by
  funext t; unfold path; rw [arcAt_congr h, ray_congr h h']

/-- The way along a path. -/
lemma path_linked (hf : f ≤ 0) (s t : ℝ) :
    Linked f (path f β l α s) (path f β l α t) ((1 - f) * |t - s|) := by
  have hb : 0 < 1 - f := by linarith
  have h := Linked.ray (β := β) (l₀ := l) (f := f) (by linarith) α
    (arcAt (ecc f) β α ((1 - f) * s)) (arcAt (ecc f) β α ((1 - f) * t))
  rw [reach_arcAt (ecc_nonpos hf), reach_arcAt (ecc_nonpos hf), ← mul_sub, abs_mul,
    abs_of_pos hb] at h
  exact h

/-- Paths from another start. -/
lemma path_shift (hf : f ≤ 0) {β' l' r : ℝ} (h : path f β l α r = ray f β' l' 0 0) :
    ∃ α', ∀ t, path f β l α (r + t) = path f β' l' α' t := by
  have he := ecc_nonpos hf
  obtain ⟨α', _, hτ⟩ := ray_shift (by linarith) h
  refine ⟨α', fun t => ?_⟩
  have h1 : arcAt (ecc f) β α ((1 - f) * (r + t)) =
      arcAt (ecc f) β α ((1 - f) * r) + arcAt (ecc f) β' α' ((1 - f) * t) := by
    apply (strictMono_reach (e := ecc f) (β := β) (α := α) (by linarith)).injective
    rw [(hτ _).2.2, reach_arcAt he, reach_arcAt he, reach_arcAt he]; ring
  unfold path
  rw [h1, (hτ _).1]

lemma path_reverse (hf : f ≤ 0) : (fun t => path f β l α (-t)) = path f β l (α + π) := by
  have he := ecc_nonpos hf
  funext t
  have h1 : arcAt (ecc f) β (α + π) ((1 - f) * t) = -arcAt (ecc f) β α ((1 - f) * -t) := by
    apply (strictMono_reach (e := ecc f) (β := β) (α := α + π) (by linarith)).injective
    rw [reach_arcAt he, reach_pi β α (-_), neg_neg, reach_arcAt he]; ring
  unfold path
  rw [h1, ray_pi, neg_neg]

/-- Two paths with the same start have common coordinates of the start. -/
lemma common_start (hf : f ≤ 0) {g h : ℝ → Space} (hg : g ∈ paths f) (hh : h ∈ paths f)
    (h0 : g 0 = h 0) : ∃ β l α₁ α₂, β = lat f (g 0) ∧ g = path f β l α₁ ∧ h = path f β l α₂ := by
  obtain ⟨β₁, l₁, a₁, rfl⟩ := hg
  obtain ⟨β₂, l₂, a₂, rfl⟩ := hh
  have hf1 : f < 1 := by linarith
  obtain ⟨l, hl⟩ := exists_coordinates hf1 (path_mem (β := β₁) (l := l₁) (α := a₁) hf1 0)
  obtain ⟨α₁, h₁⟩ := path_shift hf hl
  obtain ⟨α₂, h₂⟩ := path_shift hf (h0.symm.trans hl)
  refine ⟨_, l, α₁, α₂, rfl, ?_, ?_⟩
  · funext t; rw [← h₁ t, zero_add]
  · funext t; rw [← h₂ t, zero_add]

end basics

/-! ### The velocity of a path -/

lemma hasDerivAt_arcAt_fixed {e : ℝ} (he : e ≤ 0) {g : ℝ → ℝ} {g' x : ℝ} (hg : HasDerivAt g g' x) :
    HasDerivAt (fun x => arcAt e β α (g x)) (g' / vel e β α (arcAt e β α (g x))) x := by
  exact hasDerivAt_of_equation (F := fun _ t => reach e β α t) (w := fun p => vel e β α p.2)
    (R' := g') (s := fun x => arcAt e β α (g x)) (g := g)
    (fun x t => hasDerivAt_reach_arc t) (fun x t => one_le_vel he t)
    ((continuous_vel' α).comp continuous_snd) (fun x => reach_arcAt he _) (hg.sub_const _)

/-- The velocity of a path. -/
lemma hasDerivAt_path (hf : f ≤ 0) (t : ℝ) : HasDerivAt (path f β l α)
    (rayRate f β l α (arcAt (ecc f) β α ((1 - f) * t)) 0
      ((1 - f) / vel (ecc f) β α (arcAt (ecc f) β α ((1 - f) * t)))) t := by
  have h1 : HasDerivAt (fun t : ℝ => (1 - f) * t) (1 - f) t := by
    simpa using (hasDerivAt_id' t).const_mul (1 - f)
  exact hasDerivAt_ray (by linarith) (hasDerivAt_const t α)
    (hasDerivAt_arcAt_fixed (ecc_nonpos hf) h1)

lemma norm_velocity_path (hf : f ≤ 0) (τ : ℝ) :
    ‖rayRate f β l α τ 0 ((1 - f) / vel (ecc f) β α τ)‖ = 1 - f := by
  have hb : 0 < 1 - f := by linarith
  have h1 := norm_sq_rayRate (β := β) (l := l) (f := f) (by linarith) α τ 0
    ((1 - f) / vel (ecc f) β α τ)
  have h2 := vel_pos (e := ecc f) (β := β) (α := α) (τ := τ) (by linarith [ecc_nonpos hf])
  rw [mul_zero, mul_zero, add_zero, mul_div_cancel₀ _ h2.ne'] at h1
  refine (sq_eq_sq₀ (norm_nonneg _) hb.le).1 ?_
  rw [h1]; ring

/-! ### The geodesics of `Geodesic.lean` as paths -/

/-- A geodesic from the arc `σ₀` on, in one of both directions. -/
theorem exists_path (hf : f ≤ 0) (g : Geodesic) (σ₀ : ℝ) {s : ℝ} (hs : s = 1 ∨ s = -1) :
    ∃ γ ∈ paths f, ∀ σ, γ (s * (g.length f σ - g.length f σ₀) / (1 - f)) = g.point f σ := by
  have hf1 : f < 1 := by linarith
  obtain ⟨l, hl⟩ := exists_coordinates hf1 (g.point_mem hf1 σ₀)
  obtain ⟨α, _, hτ⟩ := g.exists_ray hf1 σ₀ hl hs
  refine ⟨path f (lat f (g.point f σ₀)) l α, ⟨lat f (g.point f σ₀), l, α, rfl⟩, fun σ => ?_⟩
  obtain ⟨h1, h2⟩ := hτ (s * (σ - σ₀))
  have h3 : σ₀ + s * (s * (σ - σ₀)) = σ := by rcases hs with rfl | rfl <;> ring
  rw [h3] at h1 h2
  rw [h2, path_reach hf, h1]

/-! ### Shortest paths -/

/-- Two points are joined by a geodesic that is a shortest path. -/
theorem exists_shortest_path (hf : f ≤ 0) {x y : Space} (hx : x ∈ ellipsoid f) (hy : y ∈ ellipsoid f) :
    ∃ γ ∈ paths f, ∃ c, 0 ≤ c ∧ γ 0 = x ∧ γ c = y ∧ ∀ L, Linked f x y L → (1 - f) * c ≤ L := by
  have hb : 0 < 1 - f := by linarith
  obtain ⟨g, u, v, huv, hp, hl⟩ := exists_shortest_arc hf hx hy
  have hlen : 0 ≤ g.length f v - g.length f u := by
    have := (strictMono_len (e := ecc f) g.circle (ecc_lt_one (by linarith))).monotone huv
    unfold Geodesic.length; linarith
  have hmin : ∀ L, Linked f x y L → (1 - f) * ((g.length f v - g.length f u) / (1 - f)) ≤ L :=
    fun L h => by rw [mul_div_cancel₀ _ hb.ne']; exact hl _ h
  rcases hp with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · obtain ⟨γ, hγ, hσ⟩ := exists_path hf g u (Or.inl rfl)
    refine ⟨γ, hγ, (g.length f v - g.length f u) / (1 - f), by positivity, ?_, ?_, hmin⟩
    · have := hσ u
      rwa [sub_self, mul_zero, zero_div, h1] at this
    · have := hσ v
      rwa [one_mul, h2] at this
  · obtain ⟨γ, hγ, hσ⟩ := exists_path hf g v (Or.inr rfl)
    refine ⟨γ, hγ, (g.length f v - g.length f u) / (1 - f), by positivity, ?_, ?_, hmin⟩
    · have := hσ v
      rwa [sub_self, mul_zero, zero_div, h2] at this
    · have := hσ u
      rwa [neg_one_mul, neg_sub, h1] at this

lemma linked_paths (hf : f ≤ 0) {γ : ℝ → Space} (hγ : γ ∈ paths f) (s t : ℝ) :
    Linked f (γ s) (γ t) ((1 - f) * |t - s|) := by
  obtain ⟨β, l, α, rfl⟩ := hγ
  exact path_linked hf s t

/-- **A shortest path has no corner.** Two geodesics start in the same point. If the way from a point of the
first one over the start to a point of the second one is a shortest path, then the second geodesic is the
first one in the opposite direction. -/
theorem no_corner (hf : f ≤ 0) {p q : ℝ → Space} (hp : p ∈ paths f) (hq : q ∈ paths f) (h0 : p 0 = q 0)
    {r t : ℝ} (hr : 0 < r) (ht : 0 < t) (h : ∀ L, Linked f (p r) (q t) L → (1 - f) * (r + t) ≤ L) :
    (fun s => p (-s)) = q := by
  have hpi := pi_pos
  have hb : 0 < 1 - f := by linarith
  have hb2 : 0 < (1 - f) ^ 2 := by positivity
  -- Two points close to the corner
  set η := min (min r t) (min (π / 2) (π / (1 - f) ^ 2)) with hη
  have hη0 : 0 < η := lt_min (lt_min hr ht) (lt_min (by positivity) (by positivity))
  have hηr : η ≤ r := (min_le_left _ _).trans (min_le_left _ _)
  have hηt : η ≤ t := (min_le_left _ _).trans (min_le_right _ _)
  have hηπ : η ≤ π / 2 := (min_le_right _ _).trans (min_le_left _ _)
  have hηb : (1 - f) ^ 2 * η ≤ π := by
    have : η ≤ π / (1 - f) ^ 2 := (min_le_right _ _).trans (min_le_right _ _)
    rw [le_div_iff₀ hb2] at this; linarith
  have h1 := linked_paths hf hp r η
  have h2 := linked_paths hf hq η t
  obtain ⟨β, l, α₁, α₂, _, rfl, rfl⟩ := common_start hf hp hq h0
  have h3 := h _ ((h1.trans (Linked.hinge (β := β) (l := l) (α₁ := α₁) (α₂ := α₂) hf hη0.le hηπ hηb hη0.le
    hηπ hηb)).trans h2)
  rw [abs_of_nonpos (by linarith), abs_of_nonneg (by linarith), ← mul_add, ← mul_add] at h3
  have h4 := le_of_mul_le_mul_left h3 hb
  have hs : 0 < sin η := sin_pos_of_pos_of_lt_pi hη0 (by linarith)
  have hz := neg_one_le_cos (α₁ - α₂)
  have hz' := cos_le_one (α₁ - α₂)
  have k1 := sin_sq_add_cos_sq η
  -- The law of cosines
  have h5 : cos η * cos η + sin η * sin η * cos (α₁ - α₂) ≤ cos (2 * η) := by
    have m1 : -1 ≤ cos η * cos η + sin η * sin η * cos (α₁ - α₂) := by nlinarith [mul_pos hs hs]
    have m2 : cos η * cos η + sin η * sin η * cos (α₁ - α₂) ≤ 1 := by nlinarith [mul_pos hs hs]
    rw [← cos_arccos m1 m2]
    exact cos_le_cos_of_nonneg_of_le_pi (by linarith) (arccos_le_pi _) (by linarith)
  have h6 : cos (α₁ - α₂) = -1 := by
    refine le_antisymm ?_ hz
    rw [cos_two_mul] at h5
    by_contra hcon
    push Not at hcon
    nlinarith [mul_pos hs hs]
  have h7 : sin (α₁ - α₂) = 0 := by
    have := sin_sq_add_cos_sq (α₁ - α₂)
    rw [h6] at this
    exact pow_eq_zero_iff two_ne_zero |>.1 (by linarith)
  rw [path_reverse hf]
  refine path_congr ?_ ?_
  · rw [cos_add_pi, show α₁ = α₂ + (α₁ - α₂) by ring, cos_add, h6, h7]; ring
  · rw [sin_add_pi, show α₁ = α₂ + (α₁ - α₂) by ring, sin_add, h6, h7]; ring

/-- If two geodesics are shortest paths to the same point, and if the first one is a shortest path even a
little farther, then they are the same geodesic. -/
theorem eq_of_shortest (hf : f ≤ 0) {g h : ℝ → Space} (hg : g ∈ paths f) (hh : h ∈ paths f)
    (h0 : g 0 = h 0) {x c : ℝ} (hx : 0 < x) (hX : g x = h x)
    (hc : ∀ L, Linked f (g 0) (g c) L → (1 - f) * c ≤ L) (hxc : x < c) : g = h := by
  have hf1 : f < 1 := by linarith
  have shift : ∀ {γ : ℝ → Space}, γ ∈ paths f → ∀ r, (fun t => γ (r + t)) ∈ paths f := by
    rintro _ ⟨β, l, α, rfl⟩ r
    obtain ⟨l', hl'⟩ := exists_coordinates hf1 (path_mem (β := β) (l := l) (α := α) hf1 r)
    obtain ⟨α', h⟩ := path_shift hf hl'
    exact ⟨_, l', α', funext h⟩
  have reverse : ∀ {γ : ℝ → Space}, γ ∈ paths f → (fun t => γ (-t)) ∈ paths f := by
    rintro _ ⟨β, l, α, rfl⟩
    exact ⟨β, l, α + π, path_reverse hf⟩
  have := no_corner hf (reverse (shift hh x)) (shift hg x) (by simp [hX]) (r := x) (t := c - x) hx
    (by linarith) fun L hL => by
      rw [show x + (c - x) = c by ring]
      refine hc L ?_
      simpa [← h0] using hL
  funext s
  have h1 := congrFun this (s - x)
  simp only [neg_neg, add_sub_cancel] at h1
  exact h1.symm

end Crossings
