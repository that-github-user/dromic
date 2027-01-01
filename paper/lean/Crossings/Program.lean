import Crossings.Passes
import Crossings.SmallAngles

/-!
# The decisions of the program

The package `dromic` computes with rounding errors. Whether it finds the right crossings, however, depends on a few
decisions: which passes cross, in which half, whether a crossing is the closest one, and which point can be the
crossing of two segments. This file proves the rules behind them in the form in which the source code applies them
(`geodesic_crossings.rs` and `geodesic_lines.rs`).

* `rule` is the test for two passes in integers of 64 bits. It agrees with Theorem 11 (`rule_radians`, `rule_start`).
* `existsUnique_passes`: whatever the rounded longitudes are, the program finds every crossing once. Rounding moves
  it at most to the next pass (`pass_moves`).
* `middle_first`, `middle_second`, `middle_safe`: the half of the pass in which two passes cross.
* `closest_of_passes`, `beyond_neighbors`: when a crossing is the closest one.
* `unique_on_segments`, `common_end`: at most one crossing lies on two segments.
* `segments_choice`, `choice_arc`, `same_turn`: which of the two opposite crossings of the great circles can belong to
  two segments, and with which arcs.

The size of the rounding errors is not a part of this file.
-/

open Real Set

namespace Crossings

namespace Program

/-! ### Which passes cross, in integers of 64 bits -/

/-- The rule of the program (`crosses` in `geodesic_crossings.rs`). A revolution has `2 ^ 64` parts, `steep` and
`flat` are the longitudes of both passes, and `x` is the start of the flatter one as seen from the start of the
steeper one. The value is `some true` for a crossing in the first half of the steeper pass, `some false` for one in
its second half, and `none` without a crossing. -/
def rule (x steep flat : UInt64) : Option Bool :=
  if x.toBitVec.uaddOverflow flat.toBitVec then some true
  else if x - (steep - flat) < flat then some false
  else none

theorem rule_first {x steep flat : UInt64} :
    rule x steep flat = some true ↔ 2 ^ 64 - flat.toNat ≤ x.toNat := by
  have h1 := flat.toNat_lt
  unfold rule BitVec.uaddOverflow
  simp only [UInt64.toNat_toBitVec, decide_eq_true_eq]
  split_ifs with h2 h3 <;> simp <;> omega

theorem rule_second {x steep flat : UInt64} (h : flat ≤ steep) (hs : steep.toNat ≤ 2 ^ 63) :
    rule x steep flat = some false ↔ steep.toNat - flat.toNat ≤ x.toNat ∧ x.toNat < steep.toNat := by
  have h1 := x.toNat_lt
  have h2 : flat.toNat ≤ steep.toNat := h
  have h3 : (x - (steep - flat) < flat) ↔ (2 ^ 64 - (steep.toNat - flat.toNat) + x.toNat) % 2 ^ 64 < flat.toNat := by
    rw [UInt64.lt_iff_toNat_lt, UInt64.toNat_sub, UInt64.toNat_sub_of_le _ _ h]
  unfold rule BitVec.uaddOverflow
  simp only [UInt64.toNat_toBitVec, decide_eq_true_eq, h3]
  split_ifs with h4 h5 <;> simp <;> omega

/-- In radians these are the conditions of Theorem 11 (`passes_cross`). -/
theorem rule_radians {x steep flat : UInt64} (h : flat ≤ steep) (hs : steep.toNat ≤ 2 ^ 63) :
    (rule x steep flat = some true ↔
      2 * π - 2 * π * flat.toNat / 2 ^ 64 ≤ 2 * π * x.toNat / 2 ^ 64) ∧
    (rule x steep flat = some false ↔
      2 * π * steep.toNat / 2 ^ 64 - 2 * π * flat.toNat / 2 ^ 64 ≤ 2 * π * x.toNat / 2 ^ 64 ∧
        2 * π * x.toNat / 2 ^ 64 < 2 * π * steep.toNat / 2 ^ 64) := by
  have h1 := flat.toNat_lt
  have h2 : flat.toNat ≤ steep.toNat := h
  have hu : 0 < 2 * π / 2 ^ 64 := by positivity
  have le : ∀ a b : ℝ, 2 * π / 2 ^ 64 * a ≤ 2 * π / 2 ^ 64 * b ↔ a ≤ b := fun a b => mul_le_mul_iff_right₀ hu
  have lt : ∀ a b : ℝ, 2 * π / 2 ^ 64 * a < 2 * π / 2 ^ 64 * b ↔ a < b := fun a b => mul_lt_mul_iff_right₀ hu
  constructor
  · rw [rule_first, show 2 * π - 2 * π * (flat.toNat : ℝ) / 2 ^ 64 = 2 * π / 2 ^ 64 * (2 ^ 64 - flat.toNat) by
      field_simp, show 2 * π * (x.toNat : ℝ) / 2 ^ 64 = 2 * π / 2 ^ 64 * x.toNat by ring, le]
    rw [← Nat.cast_le (α := ℝ), Nat.cast_sub h1.le]
    norm_num
  · rw [rule_second h hs, show 2 * π * (steep.toNat : ℝ) / 2 ^ 64 - 2 * π * flat.toNat / 2 ^ 64 =
      2 * π / 2 ^ 64 * (steep.toNat - flat.toNat) by ring,
      show 2 * π * (x.toNat : ℝ) / 2 ^ 64 = 2 * π / 2 ^ 64 * x.toNat by ring,
      show 2 * π * (steep.toNat : ℝ) / 2 ^ 64 = 2 * π / 2 ^ 64 * steep.toNat by ring, le, lt]
    rw [← Nat.cast_le (α := ℝ), Nat.cast_sub h2, Nat.cast_lt]

/-! ### No crossing is lost, and none is found twice -/

variable {N T₁ T₂ x₀ i j n k : ℤ} {b : Bool}

/-- The program lets the pass `i` of the steeper geodesic and the pass `j` of the flatter one cross, in the first
half of the steeper pass (`true`) or in the second one (`false`). The passes have the longitudes `T₁` and `T₂`, a
revolution has the longitude `N`, and the pass 0 of the flatter geodesic starts at `x₀` as seen from the start of
the pass 0 of the steeper one. -/
def Crosses (N T₁ T₂ x₀ i j : ℤ) (b : Bool) : Prop :=
  Even (i - j) ∧ if b then N - T₂ ≤ (x₀ + j * T₂ - i * T₁) % N
    else T₁ - T₂ ≤ (x₀ + j * T₂ - i * T₁) % N ∧ (x₀ + j * T₂ - i * T₁) % N < T₁

/-- The start of the pass `j` of the flatter geodesic as seen from the start of the pass `i` of the steeper one, as the
program computes it. All sums and products drop whole revolutions. -/
def start (apart steep flat : UInt64) (i j : Int64) : UInt64 :=
  apart + -(i.toUInt64 * steep) + j.toUInt64 * flat

section mod

/-- Equal up to whole revolutions. -/
local notation a " ≈ " b => Int.ModEq (2 ^ 64) a b

lemma modEq_add (a b : UInt64) : ((a + b).toNat : ℤ) ≈ a.toNat + b.toNat := by
  rw [UInt64.toNat_add]; push_cast; exact Int.mod_modEq _ _

lemma modEq_mul (a b : UInt64) : ((a * b).toNat : ℤ) ≈ a.toNat * b.toNat := by
  rw [UInt64.toNat_mul]; push_cast; exact Int.mod_modEq _ _

lemma modEq_neg (a : UInt64) : ((-a).toNat : ℤ) ≈ -a.toNat := by
  have h1 := a.toNat_lt
  unfold Int.ModEq
  rw [UInt64.toNat_neg]
  have h2 : UInt64.size = 2 ^ 64 := rfl
  rw [h2]
  omega

lemma modEq_int (i : Int64) : (i.toUInt64.toNat : ℤ) ≈ i.toInt := by
  have h : i.toInt = (i.toUInt64.toNat : ℤ).bmod (2 ^ 64) := by
    rw [← Int64.toInt_toBitVec, BitVec.toInt_eq_toNat_bmod]; rfl
  rw [h]
  exact (Int.bmod_emod ..).symm

theorem start_eq (apart steep flat : UInt64) (i j : Int64) : ((start apart steep flat i j).toNat : ℤ) =
    (apart.toNat + j.toInt * flat.toNat - i.toInt * steep.toNat) % 2 ^ 64 := by
  have h0 : ((start apart steep flat i j).toNat : ℤ) = ((start apart steep flat i j).toNat : ℤ) % 2 ^ 64 := by
    rw [Int.emod_eq_of_lt (by positivity)]
    exact_mod_cast (start apart steep flat i j).toNat_lt
  rw [h0]
  have key : ((start apart steep flat i j).toNat : ℤ) ≈
      apart.toNat + -(i.toInt * steep.toNat) + j.toInt * flat.toNat := by
    unfold start
    refine (modEq_add _ _).trans (Int.ModEq.add ((modEq_add _ _).trans (Int.ModEq.add_left _ ?_)) ?_)
    · exact (modEq_neg _).trans (((modEq_mul _ _).trans ((modEq_int i).mul_right _)).neg)
    · exact (modEq_mul _ _).trans ((modEq_int j).mul_right _)
  have h1 : (apart.toNat + -(i.toInt * steep.toNat) + j.toInt * flat.toNat : ℤ) =
      apart.toNat + j.toInt * flat.toNat - i.toInt * steep.toNat := by ring
  rw [h1] at key
  exact key

end mod

/-- **The program follows the rule in integers.** -/
theorem rule_start {apart steep flat : UInt64} {i j : Int64} {b : Bool} (h : flat ≤ steep)
    (hs : steep.toNat ≤ 2 ^ 63) (hij : Even (i.toInt - j.toInt)) :
    rule (start apart steep flat i j) steep flat = some b ↔
      Crosses (2 ^ 64) steep.toNat flat.toNat apart.toNat i.toInt j.toInt b := by
  have h0 := start_eq apart steep flat i j
  have h1 : flat.toNat ≤ steep.toNat := h
  have h2 := flat.toNat_lt
  unfold Crosses
  rw [← h0]
  cases b
  · rw [rule_second h hs]
    simp only [Bool.false_eq_true, if_false, hij, true_and]
    omega
  · rw [rule_first]
    simp only [if_true, hij, true_and]
    omega

/-- The crossing `n` of the equator by the steeper geodesic lies on the pass `j` of the flatter one, `k`
revolutions later. The end of the pass belongs to it. -/
def On (N T₁ T₂ x₀ j n k : ℤ) : Prop := x₀ + j * T₂ < n * T₁ - k * N ∧ n * T₁ - k * N ≤ x₀ + j * T₂ + T₂

/-- The crossing of the equator next to a crossing of both geodesics. -/
def nodeOf (i : ℤ) (b : Bool) : ℤ := if b then i else i + 1

lemma crosses_iff (h₂ : 0 < T₂) (h : T₂ ≤ T₁) (hN : 2 * T₁ ≤ N) :
    Crosses N T₁ T₂ x₀ i j b ↔ Even (i - j) ∧ ∃ k, On N T₁ T₂ x₀ j (nodeOf i b) k := by
  have hN0 : 0 < N := by linarith
  have h1 := Int.emod_nonneg (x₀ + j * T₂ - i * T₁) hN0.ne'
  have h2 := Int.emod_lt_of_pos (x₀ + j * T₂ - i * T₁) hN0
  have h3 := Int.mul_ediv_add_emod (x₀ + j * T₂ - i * T₁) N
  unfold Crosses On nodeOf
  refine and_congr_right fun _ => ?_
  set q := (x₀ + j * T₂ - i * T₁) / N
  set r := (x₀ + j * T₂ - i * T₁) % N
  cases b
  · simp only [Bool.false_eq_true, if_false]
    constructor
    · rintro ⟨h4, h5⟩
      exact ⟨-q, by constructor <;> nlinarith⟩
    · rintro ⟨k, h4, h5⟩
      have h6 : (q + k) * N = q * N + k * N := by ring
      have h7 : q + k = 0 := by
        have a1 : -1 < q + k := by
          by_contra hc
          nlinarith [mul_le_mul_of_nonneg_right (show q + k ≤ -1 by omega) hN0.le]
        have a2 : q + k < 1 := by
          by_contra hc
          nlinarith [mul_le_mul_of_nonneg_right (show 1 ≤ q + k by omega) hN0.le]
        omega
      rw [h7] at h6
      constructor <;> nlinarith
  · simp only [if_true]
    constructor
    · intro h4
      exact ⟨-(q + 1), by constructor <;> nlinarith⟩
    · rintro ⟨k, h4, h5⟩
      have h6 : (q + k) * N = q * N + k * N := by ring
      have h7 : q + k = -1 := by
        have a1 : -2 < q + k := by
          by_contra hc
          nlinarith [mul_le_mul_of_nonneg_right (show q + k ≤ -2 by omega) hN0.le]
        have a2 : q + k < 0 := by
          by_contra hc
          nlinarith [mul_le_mul_of_nonneg_right (show 0 ≤ q + k by omega) hN0.le]
        omega
      rw [h7] at h6
      nlinarith

/-- Exactly one pass of the flatter geodesic contains a given place of the equator. -/
lemma existsUnique_on (h₂ : 0 < T₂) (n k : ℤ) : ∃! j, On N T₁ T₂ x₀ j n k := by
  unfold On
  set y := n * T₁ - k * N - x₀ - 1 with hy
  have h3 := Int.mul_ediv_add_emod y T₂
  have h1 := Int.emod_nonneg y h₂.ne'
  have h2 := Int.emod_lt_of_pos y h₂
  refine ⟨y / T₂, by constructor <;> nlinarith, fun j hj => ?_⟩
  obtain ⟨h4, h5⟩ := hj
  have a1 : j - y / T₂ < 1 := by
    by_contra hc
    nlinarith [mul_le_mul_of_nonneg_right (show 1 ≤ j - y / T₂ by omega) h₂.le]
  have a2 : -1 < j - y / T₂ := by
    by_contra hc
    nlinarith [mul_le_mul_of_nonneg_right (show j - y / T₂ ≤ -1 by omega) h₂.le]
  omega

/-- **No crossing is lost, and none is found twice.** Every crossing of two geodesics has two numbers
(`Pair.existsUnique_crossing`): the crossing `n` of the equator by the steeper geodesic that is next to it, and
the revolution `k`. For each pair of numbers the program accepts exactly one pair of passes. This holds for all
integers `T₂ ≤ T₁`, so rounding errors of the longitudes cannot change it. -/
theorem existsUnique_passes (h₂ : 0 < T₂) (h : T₂ ≤ T₁) (hN : 2 * T₁ ≤ N) (x₀ n k : ℤ) :
    ∃! p : ℤ × ℤ × Bool, Crosses N T₁ T₂ x₀ p.1 p.2.1 p.2.2 ∧ nodeOf p.1 p.2.2 = n ∧
      On N T₁ T₂ x₀ p.2.1 n k := by
  obtain ⟨j, hj, hu⟩ := existsUnique_on (N := N) (T₁ := T₁) (x₀ := x₀) h₂ n k
  rcases Int.even_or_odd (n - j) with he | ho
  · refine ⟨(n, j, true), ⟨(crosses_iff h₂ h hN).2 ⟨he, k, hj⟩, rfl, hj⟩, ?_⟩
    rintro ⟨i', j', b'⟩ ⟨h1, h2, h3⟩
    obtain rfl := hu j' h3
    have h4 := h1.1
    cases b'
    · simp only [nodeOf, Bool.false_eq_true, if_false] at h2 h4
      exfalso
      rw [Int.even_iff] at he h4; omega
    · simp only [nodeOf, if_true] at h2
      rw [h2]
  · have h5 : Even (n - 1 - j) := by rw [Int.even_iff]; rw [Int.odd_iff] at ho; omega
    have h6 : nodeOf (n - 1) false = n := by simp [nodeOf]
    refine ⟨(n - 1, j, false), ⟨(crosses_iff h₂ h hN).2 ⟨h5, k, by rw [h6]; exact hj⟩, h6, hj⟩, ?_⟩
    rintro ⟨i', j', b'⟩ ⟨h1, h2, h3⟩
    obtain rfl := hu j' h3
    have h4 := h1.1
    cases b'
    · simp only [nodeOf, Bool.false_eq_true, if_false] at h2
      rw [← h2]; simp
    · simp only [nodeOf, if_true] at h2 h4
      exfalso
      rw [Int.odd_iff] at ho; rw [Int.even_iff] at h4; omega

/-- **Rounding moves a crossing at most to the next pass.** The passes of the flatter geodesic start at `start`,
and one crossing of the equator lies on the pass `j`. If all of these longitudes change by at most `ε`, less than
half of a pass, it lies on this pass, on the one before it, or on the one behind it. -/
theorem pass_moves {start start' : ℤ → ℝ} {P ε node node' : ℝ} {j j' : ℤ} (hP : 2 * ε < P)
    (hs : ∀ j, start j = start 0 + j * P) (h1 : |start' j' - start j'| ≤ ε)
    (h2 : |start' (j' + 1) - start (j' + 1)| ≤ ε) (hn : |node' - node| ≤ ε)
    (hj : node ∈ Ioc (start j) (start (j + 1))) (hj' : node' ∈ Ioc (start' j') (start' (j' + 1))) :
    |j' - j| ≤ 1 := by
  have hε : 0 ≤ ε := (abs_nonneg _).trans hn
  rw [abs_le] at h1 h2 hn
  obtain ⟨a1, a2⟩ := hj
  obtain ⟨b1, b2⟩ := hj'
  rw [hs] at a1 a2 h1 h2
  push_cast at a2 h2
  have c1 : ((j' - j : ℤ) : ℝ) * P < 2 * P := by push_cast; linarith [h1.1, hn.2]
  have c2 : -(2 * P) < ((j' - j : ℤ) : ℝ) * P := by push_cast; linarith [h2.2, hn.1]
  have hP0 : 0 < P := by linarith
  have c3 : ((j' - j : ℤ) : ℝ) < 2 := lt_of_mul_lt_mul_right c1 hP0.le
  have c4 : (-2 : ℝ) < ((j' - j : ℤ) : ℝ) := by
    apply lt_of_mul_lt_mul_right (a := P) _ hP0.le
    linarith
  have c5 : j' - j < 2 := by exact_mod_cast c3
  have c6 : -2 < j' - j := by exact_mod_cast c4
  rw [abs_le]; omega

/-! ### In which half they cross -/

section middle

variable {P₁ P₂ x δ : ℝ}

/-- If two passes cross in the first half of the steeper one, the middle of the flatter pass lies to the west of
its middle. -/
theorem middle_first (h : P₂ ≤ P₁) (h1 : P₁ ≤ π) (h2 : P₂ < π) (hx : x ∈ Ico (2 * π - P₂) (2 * π)) :
    sin (x - (P₁ - P₂) / 2) < 0 := by
  rw [← sin_sub_two_pi]
  exact sin_neg_of_neg_of_neg_pi_lt (by linarith [hx.2]) (by linarith [hx.1])

/-- If they cross in its second half, the middle of the flatter pass does not lie to the west. -/
theorem middle_second (h : P₂ ≤ P₁) (h1 : P₁ ≤ π) (hx : x ∈ Ico (P₁ - P₂) P₁) :
    0 ≤ sin (x - (P₁ - P₂) / 2) :=
  sin_nonneg_of_nonneg_of_le_pi (by linarith [hx.1]) (by linarith [hx.2])

/-- **The middles are safe.** The decision does not change if the longitude `x` has an error `δ` that is smaller
than half of `P₁ - P₂` and half of `2 π - P₁ - P₂`. If the starts of the passes decided, any error could change
it, because a crossing next to the equator belongs to `x = 0`. -/
theorem middle_safe (h1 : P₁ ≤ π) (hδ : |δ| < (P₁ - P₂) / 2) (hδ' : |δ| < π - (P₁ + P₂) / 2) :
    (x ∈ Ico (2 * π - P₂) (2 * π) → sin (x + δ - (P₁ - P₂) / 2) < 0) ∧
      (x ∈ Ico (P₁ - P₂) P₁ → 0 < sin (x + δ - (P₁ - P₂) / 2)) := by
  obtain ⟨d1, d2⟩ := abs_lt.1 hδ
  obtain ⟨d3, d4⟩ := abs_lt.1 hδ'
  constructor
  · intro hx
    rw [← sin_sub_two_pi]
    exact sin_neg_of_neg_of_neg_pi_lt (by linarith [hx.2]) (by linarith [hx.1])
  · intro hx
    exact sin_pos_of_pos_of_lt_pi (by linarith [hx.1]) (by linarith [hx.2])

end middle

/-! ### The closest crossing -/

section closest

variable {f : ℝ} {g₁ g₂ : Geodesic}

/-- **Test for the closest crossing on the passes.** The bound is half of the sum of both passes. -/
theorem closest_of_passes (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ : ℝ}
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂) (s₁ s₂ : ℝ)
    (hd : |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤ (g₁.halfLength f + g₂.halfLength f) / 2) :
    |g₁.length f q₁ - s₁| + |g₂.length f q₂ - s₂| ≤ |g₁.length f r₁ - s₁| + |g₂.length f r₂ - s₂| := by
  by_cases hQR : (q₁, q₂) = (r₁, r₂)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.injEq .. ▸ hQR
    exact le_rfl
  · have h1 := distance h₀ hf hne hQ hR hQR
    have h2 := abs_sub_le (g₁.length f r₁) s₁ (g₁.length f q₁)
    have h3 := abs_sub_le (g₂.length f r₂) s₂ (g₂.length f q₂)
    rw [abs_sub_comm s₁] at h2
    rw [abs_sub_comm s₂] at h3
    linarith

/-- A crossing that lies neither on the pass `p` of the given place nor on the pass before it or behind it is
farther away than `1 + min u (1 - u)` passes, where the place divides its pass in the ratio `u : 1 - u`. -/
lemma beyond_neighbors {p H u l : ℝ} (hH : 0 < H) (hl : l ∉ Icc ((p - 1) * H) ((p + 2) * H)) :
    (1 + min u (1 - u)) * H < |l - (p + u) * H| := by
  have h1 := min_le_left u (1 - u)
  have h2 := min_le_right u (1 - u)
  rw [mem_Icc, not_and_or, not_le, not_le] at hl
  rcases hl with hl | hl
  · apply lt_of_lt_of_le _ (neg_le_abs _); nlinarith
  · apply lt_of_lt_of_le _ (le_abs_self _); nlinarith

/-! ### Two segments -/

/-- **The passes of a segment.** The program divides the place `s₀` of the start by the length `H` of a pass and
rounds to a pass `p`. A start that lies at most `δ` behind a crossing of the equator counts for the pass before it.
A segment that is shorter than a pass by `2 δ` or more then lies on the passes `p` and `p + 1`, even with a tolerance
`t` of at most `δ` at both ends. No other pass has one of its crossings. -/
theorem two_passes {H L δ t s₀ s : ℝ} {p : ℤ} (hH : 0 < H) (hp : |(s₀ - δ) / H - 1 / 2 - p| ≤ 1 / 2) (ht : t ≤ δ)
    (hL : L ≤ H - 2 * δ) (hs : s ∈ Icc (s₀ - t) (s₀ + L + t)) : s ∈ Icc (p * H) ((p + 2) * H) := by
  rw [abs_le] at hp
  have h1 : p * H ≤ s₀ - δ := (le_div_iff₀ hH).1 (by linarith [hp.1])
  have h2 : s₀ - δ ≤ (p + 1) * H := (div_le_iff₀ hH).1 (by linarith [hp.2])
  constructor <;> linarith [hs.1, hs.2]

/-- At most one crossing lies on two segments that are together shorter than a pass of each geodesic. -/
theorem unique_on_segments (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f)
    {q₁ q₂ r₁ r₂ a₁ a₂ L₁ L₂ : ℝ} (hL : L₁ + L₂ < g₁.halfLength f + g₂.halfLength f)
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂)
    (hq₁ : g₁.length f q₁ ∈ Icc a₁ (a₁ + L₁)) (hq₂ : g₂.length f q₂ ∈ Icc a₂ (a₂ + L₂))
    (hr₁ : g₁.length f r₁ ∈ Icc a₁ (a₁ + L₁)) (hr₂ : g₂.length f r₂ ∈ Icc a₂ (a₂ + L₂)) :
    (q₁, q₂) = (r₁, r₂) := by
  by_contra hQR
  have h1 := distance h₀ hf hne hQ hR hQR
  have h2 : |g₁.length f r₁ - g₁.length f q₁| ≤ L₁ := by
    rw [abs_le]; constructor <;> linarith [hq₁.1, hq₁.2, hr₁.1, hr₁.2]
  have h3 : |g₂.length f r₂ - g₂.length f q₂| ≤ L₂ := by
    rw [abs_le]; constructor <;> linarith [hq₂.1, hq₂.2, hr₂.1, hr₂.2]
  linarith

/-- **A common end.** Two segments of at most half a revolution start at the same point. If they have another
point in common, this is the other end of both. -/
theorem common_end (h₀ : 0 ≤ f) (hf : f < 1) (hne : g₁.track f ≠ g₂.track f) {q₁ q₂ r₁ r₂ L₁ L₂ : ℝ}
    (hL₁ : L₁ ≤ g₁.halfLength f) (hL₂ : L₂ ≤ g₂.halfLength f)
    (hQ : g₁.point f q₁ = g₂.point f q₂) (hR : g₁.point f r₁ = g₂.point f r₂) (hQR : (q₁, q₂) ≠ (r₁, r₂))
    (h₁ : |g₁.length f r₁ - g₁.length f q₁| ≤ L₁) (h₂ : |g₂.length f r₂ - g₂.length f q₂| ≤ L₂) :
    |g₁.length f r₁ - g₁.length f q₁| = L₁ ∧ |g₂.length f r₂ - g₂.length f q₂| = L₂ := by
  have h1 := distance h₀ hf hne hQ hR hQR
  constructor <;> linarith

end closest

/-! ### Which of the two opposite crossings of the great circles -/

section choice

open Complex (I)

/-- `cos (σ - m)` times the length of the vector `v = ‖v‖ exp (i σ)`: how close the arc `σ` is to the middle `m`
of a segment. -/
noncomputable def near (v : ℂ) (m : ℝ) : ℝ := cos m * v.re + sin m * v.im

lemma near_polar (r σ m : ℝ) : near (r * Complex.exp (σ * I)) m = r * cos (σ - m) := by
  have h1 : (r * Complex.exp (σ * I)).re = r * cos σ := by
    rw [Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
  have h2 : (r * Complex.exp (σ * I)).im = r * sin σ := by
    rw [Complex.im_ofReal_mul, Complex.exp_ofReal_mul_I_im]
  unfold near
  rw [h1, h2, cos_sub]; ring

lemma near_sub_le (v w : ℂ) (m : ℝ) : |near v m - near w m| ≤ ‖v - w‖ := by
  have h1 : near v m - near w m = cos m * (v - w).re + sin m * (v - w).im := by
    unfold near; rw [Complex.sub_re, Complex.sub_im]; ring
  rw [h1]
  apply abs_le_of_sq_le_sq _ (norm_nonneg _)
  rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
  nlinarith [sq_nonneg (sin m * (v - w).re - cos m * (v - w).im), sin_sq_add_cos_sq m]

/-- Seen from a direction between `L - π / 2` and `π / 2`, a segment with the arc `L` lies in front. -/
lemma cos_sub_nonneg {L τ ψ : ℝ} (hτ : τ ∈ Icc 0 L) (hψ : ψ ∈ Icc (L - π / 2) (π / 2)) : 0 ≤ cos (τ - ψ) :=
  cos_nonneg_of_neg_pi_div_two_le_of_le (by linarith [hτ.1, hψ.2]) (by linarith [hτ.2, hψ.1])

/-- **The sign.** The vector `v` points to a crossing of two great circles as seen from the given point of one of
them, and to the opposite crossing with the other sign. It turns while the longitude `x` changes, by at most `K` for
each unit. Let the geodesics cross on a segment with the arc `L`, where the longitude on the sphere is not `x₀` but
`x`. If `near` is larger than `K B` for `x₀`, the crossing has the positive sign, and if it is smaller than
`-K B`, the negative one. The program uses the directions `π / 2` (does the point lie ahead of the start?) and
`L / 2` (does it lie on the side of the middle?). -/
theorem choice_sign {v : ℝ → ℂ} {K B x₀ x L τ ψ ρ : ℝ} (hv : ∀ x y, ‖v x - v y‖ ≤ K * |x - y|) (hK : 0 ≤ K)
    (hB : |x₀ - x| ≤ B) (hτ : τ ∈ Icc 0 L) (hψ : ψ ∈ Icc (L - π / 2) (π / 2))
    (hx : v x = ρ * Complex.exp (τ * I)) :
    (K * B < near (v x₀) ψ → 0 < ρ) ∧ (near (v x₀) ψ < -(K * B) → ρ < 0) := by
  have a := (near_sub_le (v x₀) (v x) ψ).trans ((hv x₀ x).trans (mul_le_mul_of_nonneg_left hB hK))
  rw [hx, near_polar, abs_le] at a
  have c := cos_sub_nonneg hτ hψ
  constructor <;> intro h <;> by_contra hρ <;> rw [not_lt] at hρ
  · linarith [mul_nonpos_of_nonpos_of_nonneg hρ c]
  · linarith [mul_nonneg hρ c]

variable {v₁ v₂ : ℝ → ℂ} {K B x₀ x L₁ L₂ ψ₁ ψ₂ : ℝ}

/-- **The revolutions.** Follow the arcs `σ₁` and `σ₂` of the crossing from the longitude `x` of `choice_sign`,
where they lie on both segments, back to `x₀`. If one of the values `near` is larger than `K B`, both arcs still lie
less than a quarter of a revolution beside the segments. No revolution is missing. -/
theorem choice_arc {r σ₁ σ₂ : ℝ → ℝ} (h₁ : ∀ x y, ‖v₁ x - v₁ y‖ ≤ K * |x - y|)
    (h₂ : ∀ x y, ‖v₂ x - v₂ y‖ ≤ K * |x - y|) (hK : 0 ≤ K) (hB : |x₀ - x| ≤ B) (hL₁ : L₁ ≤ π) (hL₂ : L₂ ≤ π)
    (hr : ∀ y ∈ uIcc x x₀, 0 ≤ r y) (hσ₁ : ContinuousOn σ₁ (uIcc x x₀)) (hσ₂ : ContinuousOn σ₂ (uIcc x x₀))
    (hv₁ : ∀ y ∈ uIcc x x₀, v₁ y = r y * Complex.exp (σ₁ y * I))
    (hv₂ : ∀ y ∈ uIcc x x₀, v₂ y = r y * Complex.exp (σ₂ y * I))
    (hτ₁ : σ₁ x ∈ Icc 0 L₁) (hτ₂ : σ₂ x ∈ Icc 0 L₂)
    (hc : K * B < near (v₁ x₀) ψ₁ ∨ K * B < near (v₂ x₀) ψ₂) :
    σ₁ x₀ ∈ Ioo (-(π / 2)) (L₁ + π / 2) ∧ σ₂ x₀ ∈ Ioo (-(π / 2)) (L₂ + π / 2) := by
  have hx : x ∈ uIcc x x₀ := left_mem_uIcc
  have hKB := mul_le_mul_of_nonneg_left hB hK
  -- If one vector points to the side opposite to `ψ` at `c`, no value `near` is large at `x₀`
  have opposite : ∀ {v : ℝ → ℂ} {σ : ℝ → ℝ} {ψ c : ℝ}, (∀ x y, ‖v x - v y‖ ≤ K * |x - y|) →
      (∀ y ∈ uIcc x x₀, v y = r y * Complex.exp (σ y * I)) → c ∈ uIcc x x₀ → 0 ≤ cos (σ x - ψ) →
      cos (σ c - ψ) = -1 → False := by
    intro v σ ψ c hv hvσ hcm h0 hπ
    have n1 : near (v c) ψ = -r c := by rw [hvσ c hcm, near_polar, hπ]; ring
    have n2 : 0 ≤ near (v x) ψ := by rw [hvσ x hx, near_polar]; exact mul_nonneg (hr x hx) h0
    have n3 := (near_sub_le (v x) (v c) ψ).trans (hv x c)
    have n4 : r c ≤ K * |x - c| := by linarith [le_abs_self (near (v x) ψ - near (v c) ψ)]
    have n5 : |x - c| + |x₀ - c| = |x₀ - x| := by
      rcases le_total x x₀ with hle | hle
      · rw [uIcc_of_le hle] at hcm
        rw [abs_of_nonpos (by linarith [hcm.1]), abs_of_nonneg (by linarith [hcm.2]), abs_of_nonneg (by linarith)]
        ring
      · rw [uIcc_of_ge hle] at hcm
        rw [abs_of_nonneg (by linarith [hcm.2]), abs_of_nonpos (by linarith [hcm.1]), abs_of_nonpos (by linarith)]
        ring
    have n6 : ∀ {w : ℝ → ℂ} {φ : ℝ → ℝ} {M : ℝ}, (∀ x y, ‖w x - w y‖ ≤ K * |x - y|) →
        (∀ y ∈ uIcc x x₀, w y = r y * Complex.exp (φ y * I)) → near (w x₀) M ≤ K * B := by
      intro w φ M hw hwφ
      have m1 : near (w c) M ≤ r c := by
        rw [hwφ c hcm, near_polar]
        exact mul_le_of_le_one_right (hr c hcm) (cos_le_one _)
      have m2 := (near_sub_le (w x₀) (w c) M).trans (hw x₀ c)
      have m3 := le_abs_self (near (w x₀) M - near (w c) M)
      have m4 : K * |x - c| + K * |x₀ - c| = K * |x₀ - x| := by rw [← mul_add, n5]
      linarith
    rcases hc with h | h
    · exact absurd h (not_lt.2 (n6 h₁ hv₁))
    · exact absurd h (not_lt.2 (n6 h₂ hv₂))
  have key : ∀ {v : ℝ → ℂ} {σ : ℝ → ℝ} {L : ℝ}, (∀ x y, ‖v x - v y‖ ≤ K * |x - y|) → L ≤ π →
      ContinuousOn σ (uIcc x x₀) → (∀ y ∈ uIcc x x₀, v y = r y * Complex.exp (σ y * I)) → σ x ∈ Icc 0 L →
      σ x₀ ∈ Ioo (-(π / 2)) (L + π / 2) := by
    intro v σ L hv hL hσ hvσ hτ
    have hπ := pi_pos
    constructor <;> by_contra hge <;> rw [not_lt] at hge
    · obtain ⟨c, hcm, hcπ⟩ := intermediate_value_uIcc hσ
        (mem_uIcc_of_ge hge (by linarith [hτ.1]) : -(π / 2) ∈ uIcc (σ x) (σ x₀))
      apply opposite (ψ := π / 2) hv hvσ hcm
      · exact cos_sub_nonneg hτ ⟨by linarith, le_rfl⟩
      · rw [hcπ, show -(π / 2) - π / 2 = -π by ring, cos_neg, cos_pi]
    · obtain ⟨c, hcm, hcπ⟩ := intermediate_value_uIcc hσ
        (mem_uIcc_of_le (by linarith [hτ.2]) hge : L + π / 2 ∈ uIcc (σ x) (σ x₀))
      apply opposite (ψ := L - π / 2) hv hvσ hcm
      · exact cos_sub_nonneg hτ ⟨le_rfl, by linarith⟩
      · rw [hcπ, show L + π / 2 - (L - π / 2) = π by ring, cos_pi]
  exact ⟨key h₁ hL₁ hσ₁ hv₁ hτ₁, key h₂ hL₂ hσ₂ hv₂ hτ₂⟩

/-- The program knows an arc `σ` only up to a revolution, as a number `a` between `-π` and `π`. It is the right one
if it is not smaller than `L - 3 π / 2`. -/
lemma same_turn {σ a L : ℝ} (hσ : σ ∈ Ioo (-(π / 2)) (L + π / 2)) (ha : a ∈ Ioc (-π) π)
    (h : L - 3 * π / 2 ≤ a) {m : ℤ} (hm : σ = a + 2 * π * m) : σ = a := by
  have hπ := pi_pos
  have h1 : (m : ℝ) < 1 := by
    by_contra hge
    rw [not_lt] at hge
    nlinarith [hσ.2, mul_le_mul_of_nonneg_left hge (by positivity : (0 : ℝ) ≤ 2 * π)]
  have h2 : (-1 : ℝ) < m := by
    by_contra hge
    rw [not_lt] at hge
    nlinarith [hσ.1, ha.2, mul_le_mul_of_nonneg_left hge (by positivity : (0 : ℝ) ≤ 2 * π)]
  have h3 : m = 0 := by
    have h4 : m < 1 := by exact_mod_cast h1
    have h5 : -1 < m := by exact_mod_cast h2
    omega
  rw [hm, h3]; simp

end choice

/-! ### The great circles of the program -/

/-- A great circle of the auxiliary sphere through a given point: sine and cosine of the reduced latitude of this
point and of the azimuth there. -/
structure Through where
  s : ℝ
  c : ℝ
  sa : ℝ
  ca : ℝ
  point : s ^ 2 + c ^ 2 = 1
  azimuth : sa ^ 2 + ca ^ 2 = 1

namespace Through

variable (g h : Through) (x y : ℝ)

/-- `sin α₀`, the constant of the geodesic. -/
def S : ℝ := g.c * g.sa

/-- The numbers `d₁` and `n₁` of the program (`Lines::values`). They belong to the crossing of two great circles
as seen from the given point of the first one, and `x` is the longitude of the given point of the second one. -/
noncomputable def value₁ : ℂ :=
  ⟨g.ca * h.sa * (1 - (g.c * h.c + g.s * h.s)) + (g.sa * h.ca - g.ca * h.sa) +
      (g.ca * h.ca * g.s + g.sa * h.sa * h.s) * sin x +
      (g.ca * h.sa * (g.s * h.s) - g.sa * h.ca) * (1 - cos x),
    -((h.s * g.c - h.c * g.s) * h.sa) + g.c * h.ca * sin x + h.s * g.c * h.sa * (1 - cos x)⟩

/-- The numbers `d₂` and `n₂`, the same crossing as seen from the given point of the second great circle. -/
noncomputable def value₂ : ℂ :=
  ⟨-(g.sa * h.ca * (1 - (g.c * h.c + g.s * h.s))) + (g.sa * h.ca - g.ca * h.sa) +
      (g.ca * h.ca * h.s + g.sa * h.sa * g.s) * sin x +
      (g.ca * h.sa - g.sa * h.ca * (g.s * h.s)) * (1 - cos x),
    -((h.s * g.c - h.c * g.s) * g.sa) + h.c * g.ca * sin x - g.s * h.c * g.sa * (1 - cos x)⟩

/-- The place after the arc `σ` on the first great circle, whose given point has the longitude 0. -/
noncomputable def place₁ (σ : ℝ) : ℝ × ℝ × ℝ :=
  (g.c * cos σ - g.s * g.ca * sin σ, g.sa * sin σ, g.s * cos σ + g.c * g.ca * sin σ)

/-- The place after the arc `σ` on the second great circle, whose given point has the longitude `x`. -/
noncomputable def place₂ (σ : ℝ) : ℝ × ℝ × ℝ :=
  (cos x * (h.c * cos σ - h.s * h.ca * sin σ) - sin x * (h.sa * sin σ),
    sin x * (h.c * cos σ - h.s * h.ca * sin σ) + cos x * (h.sa * sin σ), h.s * cos σ + h.c * h.ca * sin σ)

/-- **What the values mean.** If both great circles meet after the arcs `τ₁` and `τ₂`, the values are these arcs in
polar coordinates, with a common factor. -/
theorem values_of_meet {τ₁ τ₂ : ℝ} (hm : g.place₁ τ₁ = h.place₂ x τ₂) :
    ∃ ρ : ℝ, g.value₁ h x = ρ * Complex.exp (τ₁ * Complex.I) ∧ g.value₂ h x = ρ * Complex.exp (τ₂ * Complex.I) := by
  have e1 := congrArg Prod.fst hm
  have e2 := congrArg (fun p => p.2.1) hm
  have e3 := congrArg (fun p => p.2.2) hm
  simp only [place₁, place₂] at e1 e2 e3
  have hω : sin x ^ 2 + cos x ^ 2 - 1 = 0 := by rw [sin_sq_add_cos_sq]; ring
  have t₁ := sin_sq_add_cos_sq τ₁
  have t₂ := sin_sq_add_cos_sq τ₂
  -- Both values have the directions of the arcs, and the same length
  have k1 : (g.value₁ h x).re * sin τ₁ - (g.value₁ h x).im * cos τ₁ = 0 := by
    simp only [value₁]
    linear_combination (cos x * h.s * h.sa - sin x * h.ca) * e1 + (cos x * h.ca + sin x * h.s * h.sa) * e2 +
      (-h.c * h.sa) * e3 + (-sin τ₂ * h.ca * h.sa) * h.point +
      (cos τ₂ * h.c * h.s * h.sa - sin τ₂ * h.ca * h.s ^ 2 * h.sa + sin τ₂ * h.ca * h.sa) * hω
  have k2 : (g.value₂ h x).re * sin τ₂ - (g.value₂ h x).im * cos τ₂ = 0 := by
    simp only [value₂]
    linear_combination (g.s * g.sa) * e1 + g.ca * e2 + (-g.c * g.sa) * e3 + (sin τ₁ * g.ca * g.sa) * g.point
  have k3 : (g.value₁ h x).re * cos τ₁ + (g.value₁ h x).im * sin τ₁ =
      (g.value₂ h x).re * cos τ₂ + (g.value₂ h x).im * sin τ₂ := by
    simp only [value₁, value₂]
    linear_combination
      (cos x * g.c * h.ca * g.sa + sin x * g.c * h.s * g.sa * h.sa - h.c * g.ca * h.sa) * e1 +
      (-cos x * g.c * h.s * g.sa * h.sa + sin x * g.c * h.ca * g.sa + h.c * g.s * g.sa * h.sa) * e2 +
      (-cos x * g.ca * h.s * h.sa + cos x * h.ca * g.s * g.sa + sin x * g.ca * h.ca +
        sin x * g.s * h.s * g.sa * h.sa) * e3 +
      (-cos x * cos τ₁ * h.ca * g.sa - cos τ₁ * sin x * h.s * g.sa * h.sa) * g.point +
      (cos x * sin τ₁ * g.c * h.s * h.sa - sin x * sin τ₁ * g.c * h.ca - sin τ₁ * h.c * g.s * h.sa) * g.azimuth +
      (-cos x * cos τ₂ * g.ca * h.sa + cos τ₂ * sin x * g.s * g.sa * h.sa) * h.point +
      (-cos x ^ 2 * sin τ₂ * g.c * h.s * g.sa + cos x * sin τ₂ * h.c * g.s * g.sa -
        sin x ^ 2 * sin τ₂ * g.c * h.s * g.sa + sin x * sin τ₂ * h.c * g.ca) * h.azimuth +
      (cos τ₂ * g.c * h.c * h.ca * g.sa - sin τ₂ * g.c * h.s * g.sa) * hω
  refine ⟨(g.value₁ h x).re * cos τ₁ + (g.value₁ h x).im * sin τ₁, ?_, ?_⟩
  · apply Complex.ext
    · rw [Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
      linear_combination -(g.value₁ h x).re * t₁ + sin τ₁ * k1
    · rw [Complex.im_ofReal_mul, Complex.exp_ofReal_mul_I_im]
      linear_combination -(g.value₁ h x).im * t₁ - cos τ₁ * k1
  · rw [k3]
    apply Complex.ext
    · rw [Complex.re_ofReal_mul, Complex.exp_ofReal_mul_I_re]
      linear_combination -(g.value₂ h x).re * t₂ + sin τ₂ * k2
    · rw [Complex.im_ofReal_mul, Complex.exp_ofReal_mul_I_im]
      linear_combination -(g.value₂ h x).im * t₂ - cos τ₂ * k2

/-- A difference of two values with the longitudes `m + d` and `m - d` is `2 sin d` times a vector that is at most
as long as `cos α₀` of the other great circle. -/
lemma norm_le_of_eq {v w u : ℂ} {d k : ℝ} (h1 : v - w = ((2 * sin d : ℝ) : ℂ) * u)
    (h2 : u.re ^ 2 + u.im ^ 2 ≤ k) : ‖v - w‖ ≤ √k * |2 * d| := by
  have h3 : ‖u‖ ≤ √k := by
    apply le_sqrt_of_sq_le
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]; linarith [h2, sq u.re, sq u.im]
  rw [h1, norm_mul, Complex.norm_real, norm_eq_abs, abs_mul, abs_mul, abs_two]
  calc 2 * |sin d| * ‖u‖ ≤ 2 * |d| * √k := by
        apply mul_le_mul _ h3 (norm_nonneg _) (by positivity)
        linarith [abs_sin_le_abs (x := d)]
    _ = √k * (2 * |d|) := by ring

/-- The first pair of values turns by at most `cos α₀` of the second great circle. -/
theorem value₁_sub_le : ‖g.value₁ h x - g.value₁ h y‖ ≤ √(1 - h.S ^ 2) * |x - y| := by
  obtain ⟨m, d, rfl, rfl⟩ : ∃ m d, x = m + d ∧ y = m - d := ⟨(x + y) / 2, (x - y) / 2, by ring, by ring⟩
  have h0 : m + d - (m - d) = 2 * d := by ring
  rw [h0]
  apply norm_le_of_eq (u := ⟨(g.ca * h.ca * g.s + g.sa * h.sa * h.s) * cos m +
    (g.ca * h.sa * (g.s * h.s) - g.sa * h.ca) * sin m, g.c * h.ca * cos m + h.s * g.c * h.sa * sin m⟩)
  · apply Complex.ext
    · rw [Complex.re_ofReal_mul]
      simp only [value₁, Complex.sub_re]
      rw [sin_add, sin_sub, cos_add, cos_sub]; ring
    · rw [Complex.im_ofReal_mul]
      simp only [value₁, Complex.sub_im]
      rw [sin_add, sin_sub, cos_add, cos_sub]; ring
  · simp only [S]
    have hω : sin m ^ 2 + cos m ^ 2 = 1 := sin_sq_add_cos_sq m
    have k := sq_nonneg (cos m * g.ca * h.s * h.sa - cos m * h.ca * g.s * g.sa - sin m * g.ca * h.ca -
      sin m * g.s * h.s * g.sa * h.sa)
    linear_combination k + (cos m ^ 2 * h.ca ^ 2 + 2 * cos m * sin m * h.ca * h.s * h.sa +
        sin m ^ 2 * h.s ^ 2 * h.sa ^ 2) * g.point +
      (cos m ^ 2 * h.ca ^ 2 * g.s ^ 2 + cos m ^ 2 * h.s ^ 2 * h.sa ^ 2 +
        2 * cos m * sin m * h.ca * g.s ^ 2 * h.s * h.sa - 2 * cos m * sin m * h.ca * h.s * h.sa +
        sin m ^ 2 * h.ca ^ 2 + sin m ^ 2 * g.s ^ 2 * h.s ^ 2 * h.sa ^ 2) * g.azimuth +
      h.sa ^ 2 * h.point + (cos m ^ 2 + sin m ^ 2) * h.azimuth + (h.s ^ 2 * h.sa ^ 2 - h.sa ^ 2 + 1) * hω

theorem value₂_sub_le : ‖g.value₂ h x - g.value₂ h y‖ ≤ √(1 - g.S ^ 2) * |x - y| := by
  obtain ⟨m, d, rfl, rfl⟩ : ∃ m d, x = m + d ∧ y = m - d := ⟨(x + y) / 2, (x - y) / 2, by ring, by ring⟩
  have h0 : m + d - (m - d) = 2 * d := by ring
  rw [h0]
  apply norm_le_of_eq (u := ⟨(g.ca * h.ca * h.s + g.sa * h.sa * g.s) * cos m +
    (g.ca * h.sa - g.sa * h.ca * (g.s * h.s)) * sin m, h.c * g.ca * cos m - g.s * h.c * g.sa * sin m⟩)
  · apply Complex.ext
    · rw [Complex.re_ofReal_mul]
      simp only [value₂, Complex.sub_re]
      rw [sin_add, sin_sub, cos_add, cos_sub]; ring
    · rw [Complex.im_ofReal_mul]
      simp only [value₂, Complex.sub_im]
      rw [sin_add, sin_sub, cos_add, cos_sub]; ring
  · simp only [S]
    have hω : sin m ^ 2 + cos m ^ 2 = 1 := sin_sq_add_cos_sq m
    have k := sq_nonneg (cos m * g.ca * h.s * h.sa - cos m * h.ca * g.s * g.sa - sin m * g.ca * h.ca -
      sin m * g.s * h.s * g.sa * h.sa)
    linear_combination k + g.sa ^ 2 * g.point +
      (cos m ^ 2 * h.c ^ 2 + cos m ^ 2 * h.ca ^ 2 * h.s ^ 2 + cos m ^ 2 * h.s ^ 2 * h.sa ^ 2 +
        sin m ^ 2 * h.ca ^ 2 + sin m ^ 2 * h.sa ^ 2) * g.azimuth +
      (-cos m ^ 2 * g.sa ^ 2 + cos m ^ 2 - 2 * cos m * sin m * g.ca * g.s * g.sa +
        sin m ^ 2 * g.s ^ 2 * g.sa ^ 2) * h.point +
      (cos m ^ 2 * g.s ^ 2 * g.sa ^ 2 - cos m ^ 2 * h.s ^ 2 * g.sa ^ 2 + cos m ^ 2 * h.s ^ 2 -
        2 * cos m * sin m * g.ca * g.s * h.s ^ 2 * g.sa + 2 * cos m * sin m * g.ca * g.s * g.sa +
        sin m ^ 2 * g.s ^ 2 * h.s ^ 2 * g.sa ^ 2 - sin m ^ 2 * g.sa ^ 2 + sin m ^ 2) * h.azimuth +
      (g.s ^ 2 * g.sa ^ 2 - g.sa ^ 2 + 1) * hω

end Through

/-- **The rule for two segments.** Two geodesics lead through given points, and the segments have the arcs `L₁` and
`L₂`. The program knows the longitude `x₀` between the given points, and for this longitude the great circles
cross at two opposite points. Let the geodesics cross on both segments, after the arcs `τ₁` and `τ₂`. The great
circles cross there for another longitude `x`, where the values are these arcs with a factor `ρ`. If one of the four
numbers `Im value₁`, `Im value₂`, and `near` is larger than the bound, `ρ` is positive, so the crossing belongs to
the point with these values and not to the opposite one. If one of them is smaller than minus the bound, it
does not belong to this point. The bound of `|x₀ - x|` follows from `lost_le`. -/
theorem segments_choice (g h : Through) {f x₀ x L₁ L₂ τ₁ τ₂ : ℝ} (hL₁ : L₁ ≤ π) (hL₂ : L₂ ≤ π)
    (hτ₁ : τ₁ ∈ Icc 0 L₁) (hτ₂ : τ₂ ∈ Icc 0 L₂) (hm : g.place₁ τ₁ = h.place₂ x τ₂)
    (hx : |x₀ - x| ≤ f * (|g.S| * L₁ + |h.S| * L₂)) :
    ∃ ρ : ℝ, g.value₁ h x = ρ * Complex.exp (τ₁ * Complex.I) ∧ g.value₂ h x = ρ * Complex.exp (τ₂ * Complex.I) ∧
      (√(max (1 - g.S ^ 2) (1 - h.S ^ 2)) * (f * (|g.S| * L₁ + |h.S| * L₂)) <
        max (max (g.value₁ h x₀).im (near (g.value₁ h x₀) (L₁ / 2)))
          (max (g.value₂ h x₀).im (near (g.value₂ h x₀) (L₂ / 2))) → 0 < ρ) ∧
      (min (min (g.value₁ h x₀).im (near (g.value₁ h x₀) (L₁ / 2)))
          (min (g.value₂ h x₀).im (near (g.value₂ h x₀) (L₂ / 2))) <
        -(√(max (1 - g.S ^ 2) (1 - h.S ^ 2)) * (f * (|g.S| * L₁ + |h.S| * L₂))) → ρ < 0) := by
  obtain ⟨ρ, h1, h2⟩ := g.values_of_meet h x hm
  have im : ∀ v : ℂ, v.im = near v (π / 2) := fun v => by
    unfold near; rw [cos_pi_div_two, sin_pi_div_two]; ring
  have hπ := pi_pos
  have l1 : ∀ y z, ‖g.value₁ h y - g.value₁ h z‖ ≤ √(max (1 - g.S ^ 2) (1 - h.S ^ 2)) * |y - z| := fun y z =>
    (g.value₁_sub_le h y z).trans (mul_le_mul_of_nonneg_right (sqrt_le_sqrt (le_max_right _ _)) (abs_nonneg _))
  have l2 : ∀ y z, ‖g.value₂ h y - g.value₂ h z‖ ≤ √(max (1 - g.S ^ 2) (1 - h.S ^ 2)) * |y - z| := fun y z =>
    (g.value₂_sub_le h y z).trans (mul_le_mul_of_nonneg_right (sqrt_le_sqrt (le_max_left _ _)) (abs_nonneg _))
  have a1 := choice_sign (ψ := π / 2) l1 (sqrt_nonneg _) hx hτ₁ ⟨by linarith, le_rfl⟩ h1
  have a2 := choice_sign (ψ := L₁ / 2) l1 (sqrt_nonneg _) hx hτ₁ ⟨by linarith, by linarith⟩ h1
  have a3 := choice_sign (ψ := π / 2) l2 (sqrt_nonneg _) hx hτ₂ ⟨by linarith, le_rfl⟩ h2
  have a4 := choice_sign (ψ := L₂ / 2) l2 (sqrt_nonneg _) hx hτ₂ ⟨by linarith, by linarith⟩ h2
  refine ⟨ρ, h1, h2, fun hc => ?_, fun hc => ?_⟩
  · rw [im, im] at hc
    rcases lt_max_iff.1 hc with hc | hc <;> rcases lt_max_iff.1 hc with hc | hc
    exacts [a1.1 hc, a2.1 hc, a3.1 hc, a4.1 hc]
  · rw [im, im] at hc
    rcases min_lt_iff.1 hc with hc | hc <;> rcases min_lt_iff.1 hc with hc | hc
    exacts [a1.2 hc, a2.2 hc, a3.2 hc, a4.2 hc]

/-- On the ellipsoid a geodesic loses at most the longitude `f S |v - u|` between the arcs `u` and `v`, compared with
its great circle. -/
theorem lost_le {f : ℝ} (h₀ : 0 ≤ f) (hf : f < 1) (g : Geodesic) (u v : ℝ) :
    |ecc f * g.S * lag (ecc f) g.C v - ecc f * g.S * lag (ecc f) g.C u| ≤ f * g.S * |v - u| := by
  have he := ecc_nonneg h₀ hf
  have h2f : 0 < 2 - f := by linarith
  have hw := one_sub_le_ww g.circle h₀ hf
  have h1 : |lag (ecc f) g.C v - lag (ecc f) g.C u| ≤ 1 / (2 - f) * |v - u| := by
    have := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := lag (ecc f) g.C)
      (f' := fun σ => 1 / (1 + ww (ecc f) g.C σ)) (s := univ) (x := u) (y := v) (C := 1 / (2 - f))
      (fun σ _ => (hasDerivAt_lag σ).hasDerivWithinAt) (fun σ _ => by
        rw [norm_eq_abs, abs_of_nonneg (one_div_nonneg.2 (by linarith [hw σ]))]
        exact one_div_le_one_div_of_le h2f (by linarith [hw σ])) convex_univ (mem_univ _) (mem_univ _)
    simpa [norm_eq_abs] using this
  have h3 : ecc f * (1 / (2 - f)) = f := by unfold ecc; field_simp
  rw [← mul_sub, abs_mul, abs_of_nonneg (mul_nonneg he g.S_nonneg)]
  calc ecc f * g.S * |lag (ecc f) g.C v - lag (ecc f) g.C u|
      ≤ ecc f * g.S * (1 / (2 - f) * |v - u|) := mul_le_mul_of_nonneg_left h1 (mul_nonneg he g.S_nonneg)
    _ = ecc f * (1 / (2 - f)) * g.S * |v - u| := by ring
    _ = f * g.S * |v - u| := by rw [h3]

end Program

end Crossings
