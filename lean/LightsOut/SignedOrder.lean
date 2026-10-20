import Mathlib.Algebra.Field.ZMod
import Mathlib.GroupTheory.OrderOfElement

/-! Signed multiplicative order, Definition 4.5 of `finite_fields.tex`. -/

namespace LightsOutNumberTheory

theorem zmod_two_pow_eq_one_iff (m r : ℕ) :
    (2 : ZMod m) ^ r = 1 ↔ m ∣ 2 ^ r - 1 := by
  have hpos : 1 ≤ 2 ^ r := one_le_pow₀ (by decide)
  calc
    (2 : ZMod m) ^ r = 1 ↔
        ((1 : ℕ) : ZMod m) = ((2 ^ r : ℕ) : ZMod m) := by
          simp only [Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one, eq_comm]
    _ ↔ 1 ≡ 2 ^ r [MOD m] := ZMod.natCast_eq_natCast_iff 1 (2 ^ r) m
    _ ↔ m ∣ 2 ^ r - 1 := Nat.modEq_iff_dvd' hpos

theorem zmod_two_pow_eq_neg_one_iff (m r : ℕ) :
    (2 : ZMod m) ^ r = -1 ↔ m ∣ 2 ^ r + 1 := by
  have hcast : ((2 ^ r + 1 : ℕ) : ZMod m) = (2 : ZMod m) ^ r + 1 := by
    push_cast; rfl
  rw [eq_neg_iff_add_eq_zero, ← hcast, ZMod.natCast_eq_zero_iff]

/-- Coprimality guarantees a positive exponent with `b^r ≡ ±1 (mod n)`.
When `n = 0`, coprimality forces `b = 1`, so the statement still holds. -/
theorem exists_signed_order (b n : ℕ) (hcop : b.Coprime n) :
    ∃ r : ℕ, 0 < r ∧
      ((b : ZMod n) ^ r = 1 ∨ (b : ZMod n) ^ r = -1) := by
  by_cases hn : n = 0
  · have hb : b = 1 := (Nat.coprime_zero_right b).mp (by simpa [hn] using hcop)
    subst b
    exact ⟨1, by decide, Or.inl (by simp)⟩
  · have : NeZero n := ⟨hn⟩
    have hu : IsUnit (b : ZMod n) := (ZMod.isUnit_iff_coprime b n).mpr hcop
    have hr : 0 < orderOf (b : ZMod n) := hu.isOfFinOrder.orderOf_pos
    exact ⟨orderOf (b : ZMod n), hr, Or.inl (pow_orderOf_eq_one _)⟩

/-- The signed order `ρ_b(n)` is the least positive exponent `r` for which
`b^r ≡ 1` or `b^r ≡ -1` modulo `n`. -/
noncomputable def signedOrder (b n : ℕ) (hcop : b.Coprime n) : ℕ := by
  classical
  exact Nat.find (exists_signed_order b n hcop)

theorem signedOrder_spec (b n : ℕ) (hcop : b.Coprime n) :
    0 < signedOrder b n hcop ∧
      ((b : ZMod n) ^ signedOrder b n hcop = 1 ∨
        (b : ZMod n) ^ signedOrder b n hcop = -1) := by
  classical
  exact Nat.find_spec (exists_signed_order b n hcop)

theorem signedOrder_le_of_pow_eq_one_or_neg_one
    (b n : ℕ) (hcop : b.Coprime n) (r : ℕ) (hr : 0 < r)
    (hpow : (b : ZMod n) ^ r = 1 ∨ (b : ZMod n) ^ r = -1) :
    signedOrder b n hcop ≤ r := by
  classical
  exact Nat.find_min' (exists_signed_order b n hcop) ⟨hr, hpow⟩

/-- The signed order divides the ordinary multiplicative order, and in turn
the ordinary order divides twice the signed order. -/
theorem signedOrder_dvd_orderOf_and_dvd_two_mul
    (b n : ℕ) (hcop : b.Coprime n) :
    signedOrder b n hcop ∣ orderOf (b : ZMod n) ∧
      orderOf (b : ZMod n) ∣ 2 * signedOrder b n hcop := by
  let ρ := signedOrder b n hcop
  let H := orderOf (b : ZMod n)
  have hρ_pos : 0 < ρ := (signedOrder_spec b n hcop).1
  have hρ_spec : (b : ZMod n) ^ ρ = 1 ∨ (b : ZMod n) ^ ρ = -1 :=
    (signedOrder_spec b n hcop).2
  constructor
  · apply Nat.dvd_of_mod_eq_zero
    by_contra hrem
    have hdiv_mod : (b : ZMod n) ^ (H % ρ) *
        ((b : ZMod n) ^ ρ) ^ (H / ρ) = 1 := by
      rw [← pow_mul, ← pow_add, Nat.mod_add_div H ρ, pow_orderOf_eq_one]
    have hq_sign : ((b : ZMod n) ^ ρ) ^ (H / ρ) = 1 ∨
        ((b : ZMod n) ^ ρ) ^ (H / ρ) = -1 :=
      hρ_spec.elim (fun h1 => Or.inl (by rw [h1, one_pow]))
        (fun hneg1 => by rw [hneg1]; exact neg_one_pow_eq_or (ZMod n) (H / ρ))
    have hrem_spec : (b : ZMod n) ^ (H % ρ) = 1 ∨
        (b : ZMod n) ^ (H % ρ) = -1 := by
      rcases hq_sign with h1 | hneg1
      · rw [h1, mul_one] at hdiv_mod
        exact Or.inl hdiv_mod
      · rw [hneg1, mul_neg, mul_one, neg_eq_iff_eq_neg] at hdiv_mod
        exact Or.inr hdiv_mod
    exact (Nat.not_lt_of_ge (signedOrder_le_of_pow_eq_one_or_neg_one b n hcop
      (H % ρ) (Nat.pos_of_ne_zero hrem) hrem_spec)) (Nat.mod_lt H hρ_pos)
  · rw [orderOf_dvd_iff_pow_eq_one, mul_comm 2 ρ, pow_mul]
    rcases hρ_spec with h1 | hneg1
    · rw [h1, one_pow]
    · rw [hneg1, neg_one_sq]

end LightsOutNumberTheory
