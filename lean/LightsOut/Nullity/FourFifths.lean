import LightsOut.Nullity.Exact

/-! The `4/5` bound `5 d(n) ≤ 4 (n + 1)` of `upper_bound.tex`: its equality family
`n = 5 · 2^k - 1`, and the two-adic reduction (`thm:reduction`) to odd `n + 1`. -/

/-- The equality family of the `4/5` bound: `d(5 · 2^k - 1) = 4 · 2^k`. -/
theorem nullitySquare_five_mul_two_pow_sub_one (k : ℕ) :
    nullitySquare (5 * 2 ^ k - 1) = 4 * 2 ^ k := by
  simpa [GridFibonacci.nullitySquare_four_via_fibonacci, mul_comm] using
    nullitySquare_two_adic 5 k (by decide : Odd 5)

/-- Two-adic reduction of the `4/5` bound (`thm:reduction` of `upper_bound.tex`).
Suppose every odd `b` satisfies `5 (d(b - 1) + 2 [3 ∣ b]) ≤ 4 b`, with
`5 d(b - 1) = 4 b` only for `b = 5`. Then `5 d(n) ≤ 4 (n + 1)` for every `n`,
with equality exactly when `n = 5 · 2^k - 1`. -/
theorem nullitySquare_four_fifths_of_odd
    (hodd : ∀ b : ℕ, Odd b →
      5 * (nullitySquare (b - 1) + if 3 ∣ b then 2 else 0) ≤ 4 * b ∧
        (5 * nullitySquare (b - 1) = 4 * b → b = 5))
    (n : ℕ) :
    5 * nullitySquare n ≤ 4 * (n + 1) ∧
      (5 * nullitySquare n = 4 * (n + 1) ↔ ∃ k : ℕ, n = 5 * 2 ^ k - 1) := by
  have hfamily (k : ℕ) :
      5 * nullitySquare (5 * 2 ^ k - 1) = 4 * (5 * 2 ^ k - 1 + 1) := by
    rw [nullitySquare_five_mul_two_pow_sub_one,
      Nat.sub_add_cancel (Nat.one_le_iff_ne_zero.mpr (by positivity))]
    ring
  obtain ⟨s, b, hb, hnb⟩ := Nat.exists_eq_two_pow_mul_odd n.add_one_ne_zero
  have hd := nullitySquare_two_adic' n b s hb hnb
  obtain ⟨hle, heq⟩ := hodd b hb
  obtain ⟨Y, hY⟩ : ∃ Y, 2 ^ s = Y + 1 :=
    ⟨2 ^ s - 1, (Nat.sub_add_cancel Nat.one_le_two_pow).symm⟩
  rw [hY] at hd hnb
  have hmain : 5 * nullitySquare n ≤ 4 * (n + 1) ∧
      (5 * nullitySquare n = 4 * (n + 1) → ∃ k : ℕ, n = 5 * 2 ^ k - 1) := by
    by_cases h3 : 3 ∣ b
    · rw [ite_eq_left h3, Nat.add_sub_cancel] at hd
      rw [ite_eq_left h3] at hle
      have hlt : 5 * nullitySquare n < 4 * (n + 1) := by
        rw [hd, hnb]
        nlinarith [Nat.mul_le_mul (le_refl (Y + 1)) hle]
      exact ⟨hlt.le, fun h => absurd h hlt.ne⟩
    · rw [ite_eq_right h3, add_zero] at hd hle
      have hmul : 5 * nullitySquare n = (Y + 1) * (5 * nullitySquare (b - 1)) := by
        rw [hd]
        ring
      have hrhs : 4 * (n + 1) = (Y + 1) * (4 * b) := by
        rw [hnb]
        ring
      refine ⟨by rw [hmul, hrhs]; exact Nat.mul_le_mul (le_refl _) hle, fun h => ?_⟩
      rw [hmul, hrhs] at h
      have hb5 := heq (Nat.eq_of_mul_eq_mul_left (Nat.succ_pos Y) h)
      subst hb5
      exact ⟨s, by rw [hY]; omega⟩
  exact ⟨hmain.1, hmain.2, fun ⟨k, hk⟩ => by rw [hk]; exact hfamily k⟩
