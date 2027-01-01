import Crossings.Points

/-!
# The distance between two crossings of two geodesics
-/

open Real Set

namespace Crossings

namespace Geodesic

variable (g : Geodesic) (f : ℝ)

/-- The set of all points of a geodesic. -/
def track : Set Space := range (g.point f)

/-- The length of half a revolution. -/
noncomputable def halfLength : ℝ := half (ecc f) g.C

end Geodesic

/-- Two points of two geodesics are the same if and only if all coordinates agree. -/
lemma point_eq_iff {g₁ g₂ : Geodesic} {f σ₁ σ₂ : ℝ} (hf : f < 1) :
    g₁.point f σ₁ = g₂.point f σ₂ ↔
      cos σ₁ * cos (g₁.angle f σ₁) - g₁.S * sin σ₁ * sin (g₁.angle f σ₁) =
        cos σ₂ * cos (g₂.angle f σ₂) - g₂.S * sin σ₂ * sin (g₂.angle f σ₂) ∧
      cos σ₁ * sin (g₁.angle f σ₁) + g₁.S * sin σ₁ * cos (g₁.angle f σ₁) =
        cos σ₂ * sin (g₂.angle f σ₂) + g₂.S * sin σ₂ * cos (g₂.angle f σ₂) ∧
      g₁.C * sin σ₁ = g₂.C * sin σ₂ := by
  have h1 : (1 - f) ≠ 0 := (sub_pos.2 hf).ne'
  constructor
  · intro h
    have h0 := congrFun (congrArg (·.ofLp) h) 0
    have h2 := congrFun (congrArg (·.ofLp) h) 1
    have h3 := congrFun (congrArg (·.ofLp) h) 2
    simp only [Geodesic.point_zero, Geodesic.point_one, Geodesic.point_two] at h0 h2 h3
    exact ⟨h0, h2, mul_left_cancel₀ h1 h3⟩
  · rintro ⟨h0, h2, h3⟩
    ext i
    fin_cases i
    · simpa using h0
    · simpa using h2
    · simp [h3]

/-! ### Different steepness -/

lemma pair_of_lt {g₁ g₂ : Geodesic} {f : ℝ} (hf : f < 1) (h : g₁.S < g₂.S) :
    Pair (ecc f) g₁.S g₁.C g₂.S g₂.C where
  circle₁ := g₁.circle
  circle₂ := g₂.circle
  nonneg₁ := g₁.S_nonneg
  less := h
  north₁ := by
    refine g₁.C_nonneg.lt_of_ne fun h0 => ?_
    have h1 := g₁.circle
    have h2 : g₂.S ≤ 1 := sin_le_one _
    have h3 := g₁.S_nonneg
    rw [← h0] at h1
    nlinarith
  north₂ := g₂.C_nonneg
  small := ecc_lt_one hf

/-- Every crossing has two numbers. -/
theorem exists_numbers {g₁ g₂ : Geodesic} {f σ₁ σ₂ : ℝ} (hf : f < 1) (h : g₁.S < g₂.S)
    (hQ : g₁.point f σ₁ = g₂.point f σ₂) : ∃ n k : ℤ, ∃ t : ℝ,
      Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node) σ₁ σ₂ n k t := by
  have p := pair_of_lt hf h
  obtain ⟨h0, h1, h2⟩ := (point_eq_iff hf).1 hQ
  obtain ⟨n, t, e1, e2⟩ := p.exists_arc h2
  obtain ⟨c1, s1⟩ := polar g₁.circle g₁.S_nonneg p.small g₁.node n (p.rho_mem t)
  obtain ⟨c2, s2⟩ := polar' g₂.circle p.pos₂ p.small g₂.node σ₂
  have hd : dd g₂.C σ₂ = dd g₂.C t := by rw [e2, Pair.dd_back]
  rw [← e1, p.same_dd] at c1 s1
  rw [hd] at c2 s2
  simp only [Geodesic.angle] at h0 h1
  rw [c1, c2] at h0
  rw [s1, s2] at h1
  obtain ⟨k, hk⟩ := angles_eq (p.sqrt_dd_pos t) h0 h1
  rw [e2, p.lon_back] at hk
  exact ⟨n, -k, t, e1, e2, by unfold gap; push_cast; linarith⟩

/-- A crossing belongs to only one pair of integers. -/
theorem numbers_unique {g₁ g₂ : Geodesic} {f σ₁ σ₂ : ℝ} (hf : f < 1) (h : g₁.S < g₂.S) {n k n' k' : ℤ}
    {t t' : ℝ} (a : Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node) σ₁ σ₂ n k t)
    (b : Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node) σ₁ σ₂ n' k' t') : n = n' ∧ k = k' := by
  have p := pair_of_lt hf h
  have h1 := p.rho_mem t
  have h2 := p.rho_mem t'
  have hn : (n : ℝ) * π + rho g₁.C g₂.C t = n' * π + rho g₁.C g₂.C t' := a.arc₁.symm.trans b.arc₁
  have hpi := pi_pos
  have hnn : n = n' := by
    have h3 : (n : ℝ) - n' < 1 := by by_contra hc; push Not at hc; nlinarith [h1.1, h1.2, h2.1, h2.2]
    have h4 : (n' : ℝ) - n < 1 := by by_contra hc; push Not at hc; nlinarith [h1.1, h1.2, h2.1, h2.2]
    have h5 : n - n' < 1 := by exact_mod_cast h3
    have h6 : n' - n < 1 := by exact_mod_cast h4
    omega
  subst hnn
  have ht : t = t' := by linarith [a.arc₂.symm.trans b.arc₂]
  subst ht
  have h7 := a.apart.symm.trans b.apart
  have h8 : 2 * π * (k : ℝ) = 2 * π * k' := by linarith
  exact ⟨rfl, by exact_mod_cast mul_left_cancel₀ (by positivity) h8⟩

/-- Every pair of numbers with its arc is a crossing. -/
theorem Numbers.point_eq {g₁ g₂ : Geodesic} {f σ₁ σ₂ : ℝ} (hf : f < 1) (h : g₁.S < g₂.S)
    {n k : ℤ} {t : ℝ}
    (a : Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node) σ₁ σ₂ n k t) :
    g₁.point f σ₁ = g₂.point f σ₂ := by
  have p := pair_of_lt hf h
  obtain ⟨c1, s1⟩ := polar g₁.circle g₁.S_nonneg p.small g₁.node n (p.rho_mem t)
  obtain ⟨c2, s2⟩ := polar' g₂.circle p.pos₂ p.small g₂.node σ₂
  have hd : dd g₂.C σ₂ = dd g₂.C t := by rw [a.arc₂, Pair.dd_back]
  rw [← a.arc₁, p.same_dd] at c1 s1
  rw [hd] at c2 s2
  have hl : g₁.node + n * turn (ecc f) g₁.S g₁.C + lon (ecc f) g₁.S g₁.C (rho g₁.C g₂.C t) =
      g₂.node + lon (ecc f) g₂.S g₂.C σ₂ + (-k : ℤ) * (2 * π) := by
    have := a.apart
    rw [a.arc₂, p.lon_back]
    unfold gap at this
    push_cast; linarith
  refine (point_eq_iff hf).2 ⟨?_, ?_, ?_⟩
  · simp only [Geodesic.angle]; rw [c1, c2, hl, cos_add_int_mul_two_pi]
  · simp only [Geodesic.angle]; rw [s1, s2, hl, sin_add_int_mul_two_pi]
  · rw [a.arc₁, a.arc₂, add_comm, sin_add_int_mul_pi, sin_sub_int_mul_pi]
    have := p.same_height t
    linear_combination (-1 : ℝ) ^ n * this

/-- **One crossing for every pair of integers.** -/
theorem existsUnique_crossing {g₁ g₂ : Geodesic} {f : ℝ} (hf : f < 1) (h : g₁.S < g₂.S) (n k : ℤ) :
    ∃! σ : ℝ × ℝ, g₁.point f σ.1 = g₂.point f σ.2 ∧ ∃ t : ℝ,
      Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node) σ.1 σ.2 n k t := by
  have p := pair_of_lt hf h
  have hP : 0 < turn (ecc f) g₂.S g₂.C := by
    have h1 := p.strictMono_gap (show (0 : ℝ) < 0 + 2 * π * (1 : ℤ) by push_cast; linarith [pi_pos])
    rw [p.gap_revolution] at h1
    push_cast at h1; linarith
  have hc : Continuous (gap (ecc f) g₁.S g₁.C g₂.S g₂.C) :=
    continuous_iff_continuousAt.2 fun t => (p.hasDerivAt_gap t).continuousAt
  have surj : ∀ y, ∃ t, gap (ecc f) g₁.S g₁.C g₂.S g₂.C t = y := by
    intro y
    obtain ⟨j, hj⟩ := exists_nat_gt (|y - gap (ecc f) g₁.S g₁.C g₂.S g₂.C 0| /
      turn (ecc f) g₂.S g₂.C)
    rw [div_lt_iff₀ hP] at hj
    have h1 := p.gap_revolution (j : ℤ) 0
    have h2 := p.gap_revolution (-j : ℤ) 0
    push_cast at h1 h2
    have h3 := abs_le.1 (le_refl |y - gap (ecc f) g₁.S g₁.C g₂.S g₂.C 0|)
    have h4 : (0 : ℝ) ≤ j * turn (ecc f) g₂.S g₂.C := by positivity
    have h5 : 0 + 2 * π * -(j : ℝ) ≤ 0 + 2 * π * j := by
      have : (0 : ℝ) ≤ j := Nat.cast_nonneg j
      nlinarith [pi_pos]
    obtain ⟨t, _, ht⟩ := intermediate_value_Icc h5 hc.continuousOn
      (show y ∈ Icc _ _ from ⟨by rw [h2]; linarith, by rw [h1]; linarith⟩)
    exact ⟨t, ht⟩
  obtain ⟨t, ht⟩ := surj (2 * π * k + n * (turn (ecc f) g₁.S g₁.C + turn (ecc f) g₂.S g₂.C) -
    (g₂.node - g₁.node))
  have a : Numbers (ecc f) g₁.S g₁.C g₂.S g₂.C (g₂.node - g₁.node)
      (n * π + rho g₁.C g₂.C t) (t - n * π) n k t := ⟨rfl, rfl, ht⟩
  refine ⟨(n * π + rho g₁.C g₂.C t, t - n * π), ⟨a.point_eq hf h, t, a⟩, ?_⟩
  rintro ⟨σ₁, σ₂⟩ ⟨_, u, b⟩
  have : u = t := p.strictMono_gap.injective (b.apart.trans a.apart.symm)
  subst this
  exact Prod.ext b.arc₁ b.arc₂

lemma Numbers.lengths {e S₁ C₁ S₂ C₂ δ σ₁ σ₂ t : ℝ} {n k : ℤ}
    (a : Numbers e S₁ C₁ S₂ C₂ δ σ₁ σ₂ n k t) :
    len e C₁ σ₁ = n * half e C₁ + len e C₁ (rho C₁ C₂ t) ∧
      len e C₂ σ₂ = len e C₂ t - n * half e C₂ := by
  constructor
  · rw [a.arc₁, len_shift]
  · have := len_shift (e := e) (C := C₂) (-n) t
    push_cast at this
    rw [a.arc₂, show t - n * π = -n * π + t by ring, this]; ring

theorem distance_of_lt {g₁ g₂ : Geodesic} {f q₁ q₂ r₁ r₂ : ℝ} (h₀ : 0 ≤ f) (hf : f < 1)
    (h : g₁.S < g₂.S) (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.halfLength f + g₂.halfLength f ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have p := pair_of_lt hf h
  have he := ecc_nonneg h₀ hf
  obtain ⟨n, k, t, a⟩ := exists_numbers hf h hQ
  obtain ⟨n', k', u, b⟩ := exists_numbers hf h hR
  obtain ⟨a1, a2⟩ := a.lengths
  obtain ⟨b1, b2⟩ := b.lengths
  unfold Geodesic.halfLength Geodesic.length
  have hcases : (0 < n' - n ∨ n' - n = 0 ∧ 0 < k' - k) ∨ (0 < n - n' ∨ n - n' = 0 ∧ 0 < k - k') := by
    by_contra hcon
    have h1 : n' = n := by omega
    have h2 : k' = k := by omega
    subst h1 h2
    have : t = u := p.strictMono_gap.injective (a.apart.trans b.apart.symm)
    subst this
    exact hQR (Prod.ext (a.arc₁.trans b.arc₁.symm) (a.arc₂.trans b.arc₂.symm))
  rcases hcases with hc | hc
  · have := p.distance_of_numbers he (t := t) (u := u) (m := n' - n) (κ := k' - k)
      (by rw [a.apart, b.apart]; push_cast; ring) hc
    rw [a1, a2, b1, b2]
    convert this using 3 <;> push_cast <;> ring
  · have := p.distance_of_numbers he (t := u) (u := t) (m := n - n') (κ := k - k')
      (by rw [a.apart, b.apart]; push_cast; ring) hc
    rw [a1, a2, b1, b2, abs_sub_comm (n' * half (ecc f) g₁.C + _), abs_sub_comm (len (ecc f) g₂.C u - _)]
    convert this using 3 <;> push_cast <;> ring

/-! ### Equal steepness -/

section same

variable {g₁ g₂ : Geodesic} {f : ℝ}

lemma C_eq (hS : g₁.S = g₂.S) : g₁.C = g₂.C := by
  have h1 := g₁.circle
  have h2 := g₂.circle
  rw [hS] at h1
  exact (sq_eq_sq₀ g₁.C_nonneg g₂.C_nonneg).1 (by linarith)

/-- A vector other than zero determines the angle by which it is turned. -/
lemma turned_eq {x y a b : ℝ} (hd : 0 < x ^ 2 + y ^ 2)
    (h1 : x * cos a - y * sin a = x * cos b - y * sin b)
    (h2 : x * sin a + y * cos a = x * sin b + y * cos b) : cos a = cos b ∧ sin a = sin b := by
  constructor
  · apply mul_left_cancel₀ hd.ne'; linear_combination x * h1 + y * h2
  · apply mul_left_cancel₀ hd.ne'; linear_combination x * h2 - y * h1

/-- Two geodesics of the same steepness that pass through a point in the same direction agree. -/
lemma track_eq_of_shift (hf : f < 1) (hS : g₁.S = g₂.S) {q : ℝ} {j : ℤ}
    (hd : 0 < dd g₁.C q) (hQ : g₁.point f q = g₂.point f ((2 * j : ℤ) * π + q)) :
    g₁.track f = g₂.track f := by
  have hC := C_eq hS
  have period : ∀ x, cos ((2 * j : ℤ) * π + x) = cos x ∧ sin ((2 * j : ℤ) * π + x) = sin x := by
    intro x
    rw [show ((2 * j : ℤ) : ℝ) * π + x = x + j * (2 * π) by push_cast; ring]
    exact ⟨cos_add_int_mul_two_pi x j, sin_add_int_mul_two_pi x j⟩
  -- The difference of the angles is the same everywhere
  have shift : ∀ x, g₂.angle f ((2 * j : ℤ) * π + x) =
      g₁.angle f x + (g₂.angle f ((2 * j : ℤ) * π + q) - g₁.angle f q) := by
    intro x
    simp only [Geodesic.angle, lag_shift, hS, hC]; ring
  obtain ⟨h0, h1, _⟩ := (point_eq_iff hf).1 hQ
  rw [(period q).1, (period q).2, ← hS] at h0 h1
  rw [dd_eq' g₁.circle] at hd
  obtain ⟨hc, hs⟩ := turned_eq hd h0 h1
  have h2 : cos (g₂.angle f ((2 * j : ℤ) * π + q) - g₁.angle f q) = 1 := by
    rw [cos_sub, ← hc, ← hs]; nlinarith [sin_sq_add_cos_sq (g₁.angle f q)]
  have h3 : sin (g₂.angle f ((2 * j : ℤ) * π + q) - g₁.angle f q) = 0 := by
    rw [sin_sub, ← hc, ← hs]; ring
  have same : ∀ x, g₁.point f x = g₂.point f ((2 * j : ℤ) * π + x) := by
    intro x
    refine (point_eq_iff hf).2 ⟨?_, ?_, ?_⟩
    · rw [(period x).1, (period x).2, shift x, cos_add, sin_add, h2, h3, hS]; ring
    · rw [(period x).1, (period x).2, shift x, cos_add, sin_add, h2, h3, hS]; ring
    · rw [(period x).2, hC]
  apply Subset.antisymm
  · rintro _ ⟨x, rfl⟩
    exact ⟨_, (same x).symm⟩
  · rintro _ ⟨x, rfl⟩
    exact ⟨x - (2 * j : ℤ) * π, by rw [same]; congr 1; ring⟩

/-- An integral of an even function from `0` is odd. -/
lemma integral_neg_arc {h : ℝ → ℝ} (he : ∀ t, h (-t) = h t) (x : ℝ) :
    ∫ t in (0 : ℝ)..(-x), h t = -∫ t in (0 : ℝ)..x, h t := by
  have := intervalIntegral.integral_comp_neg (a := 0) (b := x) h
  simp only [he, neg_zero] at this
  rw [this, ← intervalIntegral.integral_symm]

lemma dd_neg (C x : ℝ) : dd C (-x) = dd C x := by unfold dd; rw [sin_neg]; ring

lemma ww_neg (e C x : ℝ) : ww e C (-x) = ww e C x := by unfold ww; rw [dd_neg]

lemma len_mirror (e C : ℝ) (j : ℤ) (x : ℝ) : len e C (j * π - x) = j * half e C - len e C x := by
  have h1 : len e C (-x) = -len e C x := integral_neg_arc (ww_neg e C) x
  rw [sub_eq_add_neg, len_shift, h1]; ring

lemma lon_mirror {e S C : ℝ} (h : S ^ 2 + C ^ 2 = 1) (hS : 0 ≤ S) (j : ℤ) (x : ℝ) :
    lon e S C (j * π - x) = j * lon e S C π - lon e S C x := by
  have h1 : lon e S C (-x) = -lon e S C x :=
    integral_neg_arc (fun t => by simp only [ww_neg, dd_neg]) x
  rw [sub_eq_add_neg, lon_shift h hS, h1]; ring

lemma sin_mirror (j : ℤ) (x : ℝ) : sin ((2 * j + 1 : ℤ) * π - x) = sin x := by
  rw [show ((2 * j + 1 : ℤ) : ℝ) * π - x = (π - x) + j * (2 * π) by push_cast; ring,
    sin_add_int_mul_two_pi, sin_pi_sub]

lemma cos_mirror (j : ℤ) (x : ℝ) : cos ((2 * j + 1 : ℤ) * π - x) = -cos x := by
  rw [show ((2 * j + 1 : ℤ) : ℝ) * π - x = (π - x) + j * (2 * π) by push_cast; ring,
    cos_add_int_mul_two_pi, cos_pi_sub]

/-- Two different geodesics of the same steepness meet only where one of them runs to the north and
the other one to the south, or at a vertex of both. -/
lemma mirror_of_eq (hf : f < 1) (hS : g₁.S = g₂.S) (hne : g₁.track f ≠ g₂.track f)
    (hC : 0 < g₁.C) {σ₁ σ₂ : ℝ} (hQ : g₁.point f σ₁ = g₂.point f σ₂) (hd : 0 < dd g₁.C σ₁) :
    ∃ j : ℤ, σ₂ = (2 * j + 1 : ℤ) * π - σ₁ := by
  have h := ((point_eq_iff hf).1 hQ).2.2
  rw [← C_eq hS] at h
  obtain ⟨j, hj | hj⟩ := sin_eq_sin_iff.1 (mul_left_cancel₀ hC.ne' h)
  · refine absurd (track_eq_of_shift (j := j) hf hS hd ?_) hne
    rw [hQ, hj]; congr 1; push_cast; ring
  · exact ⟨j, by rw [hj]; push_cast; ring⟩

/-- The distance between two crossings of geodesics of the same steepness that are neither
meridians nor the equator. -/
lemma distance_of_eq (hf : f < 1) (h₀ : 0 ≤ f) (hS : g₁.S = g₂.S)
    (hne : g₁.track f ≠ g₂.track f) (hC : 0 < g₁.C) (hpos : 0 < g₁.S) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hQR : (q₁, q₂) ≠ (r₁, r₂)) :
    g₁.halfLength f + g₂.halfLength f ≤
      |g₁.length f r₁ - g₁.length f q₁| + |g₂.length f r₂ - g₂.length f q₂| := by
  have he := ecc_lt_one hf
  have he0 := ecc_nonneg h₀ hf
  have hc := g₁.circle
  obtain ⟨i, hi⟩ := mirror_of_eq hf hS hne hC hQ (dd_pos hc hpos)
  obtain ⟨j, hj⟩ := mirror_of_eq hf hS hne hC hR (dd_pos hc hpos)
  -- The longitude at both crossings
  have key : ∀ {σ₁ σ₂ : ℝ} {j : ℤ}, g₁.point f σ₁ = g₂.point f σ₂ →
      σ₂ = (2 * j + 1 : ℤ) * π - σ₁ → ∃ k : ℤ, 2 * lon (ecc f) g₁.S g₁.C σ₁ =
        g₂.node - g₁.node + (2 * j + 1) * turn (ecc f) g₁.S g₁.C + 2 * π * k := by
    intro σ₁ σ₂ j h hσ
    obtain ⟨h0, h1, _⟩ := (point_eq_iff hf).1 h
    simp only [Geodesic.angle] at h0 h1
    obtain ⟨c1, s1⟩ := polar' hc hpos he g₁.node σ₁
    obtain ⟨c2, s2⟩ := polar' hc hpos he g₂.node σ₂
    rw [← hS, ← C_eq hS] at h0 h1
    have hd : dd g₁.C σ₂ = dd g₁.C σ₁ := by unfold dd; rw [hσ, sin_mirror]
    rw [hd] at c2 s2
    rw [c1, c2] at h0
    rw [s1, s2] at h1
    obtain ⟨k, hk⟩ := angles_eq (sqrt_pos.2 (dd_pos hc hpos)) h0 h1
    rw [hσ, lon_mirror hc hpos.le, ← turn_eq hc hpos he] at hk
    push_cast at hk
    exact ⟨k, by linarith⟩
  obtain ⟨k, hk⟩ := key hQ hi
  obtain ⟨k', hk'⟩ := key hR hj
  have hH := half_pos (e := ecc f) hc he
  have hP : turn (ecc f) g₁.S g₁.C ≤ π := by
    have : 0 ≤ lag (ecc f) g₁.C π := intervalIntegral.integral_nonneg pi_pos.le fun σ _ => by
      have := ww_nonneg (e := ecc f) (C := g₁.C) (σ := σ); positivity
    unfold turn
    have := mul_nonneg (mul_nonneg he0 hpos.le) this
    linarith
  unfold Geodesic.halfLength Geodesic.length
  rw [← C_eq hS, hi, hj, len_mirror, len_mirror]
  set H := half (ecc f) g₁.C
  set x := len (ecc f) g₁.C r₁ - len (ecc f) g₁.C q₁ with hx
  have hsum : (((2 * j + 1 : ℤ) : ℝ) * H - len (ecc f) g₁.C r₁ -
      (((2 * i + 1 : ℤ) : ℝ) * H - len (ecc f) g₁.C q₁)) = 2 * ((j - i : ℤ) : ℝ) * H - x := by
    push_cast; ring
  rw [hsum]
  rcases eq_or_ne j i with hij | hij
  · -- Both geodesics lead from `Q` to `R` with ways of the same length
    subst hij
    have hlon : lon (ecc f) g₁.S g₁.C r₁ - lon (ecc f) g₁.S g₁.C q₁ = π * (k' - k) := by linarith
    have mono : StrictMono (lon (ecc f) g₁.S g₁.C) :=
      strictMono_of_hasDerivAt_pos (hasDerivAt_lon hc hpos.le) fun t =>
        div_pos (mul_pos hpos (ww_pos hc he)) (dd_pos hc hpos)
    have hkk : k' ≠ k := by
      rintro rfl
      have : r₁ = q₁ := mono.injective (by linarith)
      subst this
      exact hQR (Prod.ext rfl (by rw [hi, hj]))
    -- A change of the longitude by `π` needs at least half a revolution
    have far : ∀ {a b : ℝ}, lon (ecc f) g₁.S g₁.C a + π ≤ lon (ecc f) g₁.S g₁.C b →
        len (ecc f) g₁.C a + H ≤ len (ecc f) g₁.C b := by
      intro a b hab
      have h1 := lon_shift (e := ecc f) hc hpos.le 1 a
      rw [← turn_eq hc hpos he] at h1
      have h2 := len_shift (e := ecc f) (C := g₁.C) 1 a
      push_cast at h1 h2
      have h3 : 1 * π + a ≤ b := mono.le_iff_le.1 (by linarith)
      have := (strictMono_len (e := ecc f) hc he).monotone h3
      linarith
    have hx2 : H ≤ |x| := by
      rcases lt_or_gt_of_ne hkk with h1 | h1
      · have h2 : (k' : ℝ) + 1 ≤ k := by exact_mod_cast h1
        have := far (a := r₁) (b := q₁) (by nlinarith [pi_pos])
        exact le_trans (by linarith) (neg_le_abs x)
      · have h2 : (k : ℝ) + 1 ≤ k' := by exact_mod_cast h1
        have := far (a := q₁) (b := r₁) (by nlinarith [pi_pos])
        exact le_trans (by linarith) (le_abs_self x)
    have : |2 * ((j - j : ℤ) : ℝ) * H - x| = |x| := by simp
    rw [this]; linarith
  · have h1 : (1 : ℝ) ≤ |((j - i : ℤ) : ℝ)| := by
      have : 1 ≤ |j - i| := Int.one_le_abs (sub_ne_zero.2 hij)
      exact_mod_cast this
    have h2 : |2 * ((j - i : ℤ) : ℝ) * H| ≤ |x| + |2 * ((j - i : ℤ) : ℝ) * H - x| := by
      have := abs_add_le x (2 * ((j - i : ℤ) : ℝ) * H - x)
      simpa using this
    rw [abs_mul, abs_mul, abs_of_pos hH, abs_two] at h2
    nlinarith

end same

end Crossings
