import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.Polynomial.Degree.IsMonicOfDegree
import Mathlib.RingTheory.Polynomial.Chebyshev
import Mathlib.RingTheory.Polynomial.Content

/-! The Fibonacci-polynomial recurrence over `ZMod 2` and its basic properties. -/

namespace GridFibonacci

open Polynomial

/-- Fibonacci polynomials over `ZMod 2`: `f₀ = 0`, `f₁ = 1`, and
`fₙ₊₂ = X * fₙ₊₁ + fₙ`. -/
noncomputable def fib : ℕ → (ZMod 2)[X]
  | 0 => 0
  | 1 => 1
  | n + 2 => X * fib (n + 1) + fib n

/-- The degree in Sutner's formula for the nullity of an `n × m` grid. -/
noncomputable def gcdDegree (n m : ℕ) : ℕ :=
  (gcd (fib (n + 1)) ((fib (m + 1)).comp (X + 1))).natDegree

/-- Every polynomial over `ZMod 2` is already normalized, including zero. -/
theorem normalize_f2_poly (p : (ZMod 2)[X]) : normalize p = p := by
  by_cases hp : p = 0
  · subst p; simp
  · apply Polynomial.Monic.normalize_eq_self
    have hbit : ∀ x : ZMod 2, x ≠ 0 → x = 1 := by decide
    exact hbit p.leadingCoeff (Polynomial.leadingCoeff_ne_zero.mpr hp)

/-- Coprime polynomials over `ZMod 2` have normalized `gcd` equal to `1`. -/
theorem gcd_eq_one_of_isCoprime {P Q : (ZMod 2)[X]} (h : IsCoprime P Q) :
    gcd P Q = 1 :=
  (normalize_gcd P Q).symm.trans
    (normalize_eq_one.mpr
      (h.isUnit_of_dvd' (gcd_dvd_left P Q) (gcd_dvd_right P Q)))

/-- Composing `X + 1` with itself over `ZMod 2` gives `X`. -/
@[simp] theorem comp_X_add_one_self :
    (X + 1 : (ZMod 2)[X]).comp (X + 1) = X := by
  simp [add_assoc, CharTwo.add_self_eq_zero]

/-- Gcd commutes with squaring over `ZMod 2[X]`, proved directly from
Mathlib's `extract_gcd`, `gcd_pow_left_dvd_pow_gcd`, and `gcd_pow_right_dvd_pow_gcd`. -/
theorem gcd_sq_f2_polynomial (P Q : (ZMod 2)[X]) :
    gcd (P ^ 2) (Q ^ 2) = (gcd P Q) ^ 2 := by
  obtain ⟨P', Q', hP, hQ, hu⟩ := extract_gcd P Q
  have hu2 : IsUnit (gcd (P' ^ 2) (Q' ^ 2)) :=
    isUnit_of_dvd_unit
      (gcd_pow_left_dvd_pow_gcd.trans
        (pow_dvd_pow_of_dvd gcd_pow_right_dvd_pow_gcd 2))
      ((hu.pow 2).pow 2)
  have h1 : gcd (P' ^ 2) (Q' ^ 2) = 1 :=
    (normalize_gcd _ _).symm.trans (normalize_eq_one.mpr hu2)
  calc
    gcd (P ^ 2) (Q ^ 2) =
        gcd ((gcd P Q) ^ 2 * P' ^ 2) ((gcd P Q) ^ 2 * Q' ^ 2) := by
      rw [← mul_pow, ← mul_pow, ← hP, ← hQ]
    _ = (gcd P Q) ^ 2 := by
      rw [gcd_mul_left, normalize_f2_poly, h1, mul_one]

@[simp] theorem fib_zero : fib 0 = 0 := rfl

@[simp] theorem fib_one : fib 1 = 1 := rfl

theorem fib_add_two (n : ℕ) :
    fib (n + 2) = X * fib (n + 1) + fib n := rfl

/-- Consecutive Fibonacci polynomials are coprime. -/
theorem fib_succ_isCoprime (n : ℕ) : IsCoprime (fib (n + 1)) (fib n) := by
  induction n with
  | zero => simpa using (isCoprime_one_left (x := (0 : (ZMod 2)[X])))
  | succ n ih => exact ih.symm.mul_add_right_left X

/-- Over `ZMod 2`, `fib n` coincides with Mathlib's Vieta–Fibonacci
(rescaled second-kind Chebyshev) polynomial `Polynomial.Chebyshev.S (ZMod 2) (n - 1)`. -/
theorem fib_eq_chebyshev_S (n : ℕ) :
    fib n = Polynomial.Chebyshev.S (ZMod 2) ((n : ℤ) - 1) := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih ih1 =>
    rw [fib_add_two, ih1, ih, ← CharTwo.sub_eq_add,
      show ((n + 2 : ℕ) : ℤ) - 1 = ((n : ℤ) - 1) + 2 by push_cast; ring,
      Polynomial.Chebyshev.S_add_two,
      show ((n : ℤ) - 1) + 1 = ((n + 1 : ℕ) : ℤ) - 1 by push_cast; ring]

@[simp] theorem fib_two : fib 2 = X := by simp [fib_add_two]

@[simp] theorem fib_three : fib 3 = X ^ 2 + 1 := by
  simp [fib_add_two]
  ring

/-- Evaluation at zero alternates with the parity of the index. -/
theorem eval_zero_fib (n : ℕ) :
    eval (0 : ZMod 2) (fib n) = if n % 2 = 0 then 0 else 1 := by
  have hstep (m : ℕ) : eval (0 : ZMod 2) (fib (m + 2)) = eval 0 (fib m) := by
    simp [fib_add_two]
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih _ =>
      rw [hstep, show (n + 2) % 2 = n % 2 by omega]
      exact ih

/-- Evaluation at one repeats with period three. -/
theorem eval_one_fib (n : ℕ) :
    eval (1 : ZMod 2) (fib n) = if n % 3 = 0 then 0 else 1 := by
  have hstep (m : ℕ) : eval (1 : ZMod 2) (fib (m + 3)) = eval 1 (fib m) := by
    rw [show m + 3 = m + 1 + 2 by omega, fib_add_two, fib_add_two m]
    simp only [eval_add, eval_mul, eval_X, one_mul]
    simp [add_assoc, add_left_comm, CharTwo.add_self_eq_zero]
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases hn : n < 3
    · have hc : n = 0 ∨ n = 1 ∨ n = 2 := by omega
      rcases hc with rfl | rfl | rfl <;> simp [fib_add_two]
    · have hs := ih (n - 3) (by omega : n - 3 < n)
      have hp := hstep (n - 3)
      rw [show n - 3 + 3 = n by omega] at hp
      rw [hp, show n % 3 = (n - 3) % 3 by omega]
      exact hs

/-- Divisibility by `X` occurs exactly at the even indices. -/
theorem X_dvd_fib_iff (n : ℕ) :
    (X : (ZMod 2)[X]) ∣ fib n ↔ 2 ∣ n := by
  rw [Polynomial.X_dvd_iff, Polynomial.coeff_zero_eq_eval_zero,
    eval_zero_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 2 = 0 <;> simp [h]

private theorem X_add_one_dvd_iff {p : (ZMod 2)[X]} :
    (X + 1 : (ZMod 2)[X]) ∣ p ↔ eval 1 p = 0 := by
  have hX : (X + 1 : (ZMod 2)[X]) = X - C (1 : ZMod 2) := by
    have hneg : -(1 : (ZMod 2)[X]) = 1 := by norm_cast
    simp [sub_eq_add_neg, hneg]
  rw [hX, Polynomial.dvd_iff_isRoot, Polynomial.IsRoot.def]

/-- Divisibility by `X + 1` occurs exactly at indices divisible by three. -/
theorem X_add_one_dvd_fib_iff (n : ℕ) :
    (X + 1 : (ZMod 2)[X]) ∣ fib n ↔ 3 ∣ n := by
  rw [X_add_one_dvd_iff, eval_one_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 3 = 0 <;> simp [h]

/-- After replacing `X` by `X + 1`, divisibility by `X + 1` occurs
exactly at the even indices. -/
theorem X_add_one_dvd_fib_shift_iff (n : ℕ) :
    (X + 1 : (ZMod 2)[X]) ∣ (fib n).comp (X + 1) ↔ 2 ∣ n := by
  rw [X_add_one_dvd_iff, eval_comp]
  have he : eval (1 : ZMod 2) (X + 1 : (ZMod 2)[X]) = 0 := by
    simp [CharTwo.add_self_eq_zero]
  rw [he, eval_zero_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 2 = 0 <;> simp [h]

/-- After replacing `X` by `X + 1`, divisibility by `X` occurs
exactly at indices divisible by three. -/
theorem X_dvd_fib_shift_iff (n : ℕ) :
    (X : (ZMod 2)[X]) ∣ (fib n).comp (X + 1) ↔ 3 ∣ n := by
  rw [Polynomial.X_dvd_iff, Polynomial.coeff_zero_eq_eval_zero, eval_comp]
  have he : eval (0 : ZMod 2) (X + 1 : (ZMod 2)[X]) = 1 := by simp
  rw [he, eval_one_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 3 = 0 <;> simp [h]

private theorem fib_double_pair (n : ℕ) :
    fib (2 * n) = X * (fib n) ^ 2 ∧
      fib (2 * n + 1) = (fib (n + 1)) ^ 2 + (fib n) ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    obtain ⟨he, ho⟩ := ih
    have hnew : fib (2 * (n + 1)) = X * (fib (n + 1)) ^ 2 := by
      rw [show 2 * (n + 1) = 2 * n + 2 by omega, fib_add_two, he, ho]
      ring_nf
      simp [CharTwo.two_eq_zero]
    constructor
    · exact hnew
    · rw [show 2 * (n + 1) + 1 = (2 * n + 1) + 2 by omega,
        fib_add_two (2 * n + 1),
        show 2 * n + 1 + 1 = 2 * (n + 1) by omega, hnew, ho,
        show n + 1 + 1 = n + 2 by omega, fib_add_two n]
      ring_nf
      simp [CharTwo.two_eq_zero]

/-- The even-index doubling identity in characteristic two. -/
theorem fib_double (n : ℕ) : fib (2 * n) = X * (fib n) ^ 2 :=
  (fib_double_pair n).1

/-- The odd-index doubling identity in characteristic two. -/
theorem fib_double_add_one (n : ℕ) :
    fib (2 * n + 1) = (fib (n + 1)) ^ 2 + (fib n) ^ 2 :=
  (fib_double_pair n).2

/-- Every odd-indexed Fibonacci polynomial over `ZMod 2` is a square. -/
theorem fib_odd_square (n : ℕ) :
    fib (2 * n + 1) = (fib (n + 1) + fib n) ^ 2 := by
  rw [fib_double_add_one, add_sq]
  simp [CharTwo.two_eq_zero]

/-- The powers `tⁿ + t⁻ⁿ` obey the Fibonacci recurrence after substituting
`X = t + t⁻¹` in a field of characteristic two. -/
private theorem laurent_step {K : Type*} [Field K] [CharP K 2]
    (t : K) (ht : t ≠ 0) (n : ℕ) :
    (t + t⁻¹) * (t ^ (n + 1) + (t⁻¹) ^ (n + 1)) +
      (t ^ n + (t⁻¹) ^ n) = t ^ (n + 2) + (t⁻¹) ^ (n + 2) := by
  have hmul : t * t⁻¹ = 1 := mul_inv_cancel₀ ht
  rw [show n + 2 = (n + 1) + 1 by omega]
  simp only [pow_succ]
  calc
    _ = t ^ n * t * t + (t⁻¹) ^ n * t⁻¹ * t⁻¹ +
          (t ^ n + (t⁻¹) ^ n) * (t * t⁻¹ + 1) := by ring
    _ = t ^ n * t * t + (t⁻¹) ^ n * t⁻¹ * t⁻¹ := by
      rw [hmul, show (1 : K) + 1 = 0 by simp [CharTwo.add_self_eq_zero]]
      ring

/-- Lemma 1.9 of `finite_fields.tex`: for `x = t + t⁻¹` and `t ≠ 0`,
`x * fₙ(x) = tⁿ + t⁻ⁿ`. Evaluation extends the coefficients from `ZMod 2`
to any field of characteristic two. -/
theorem mul_eval₂_fib_eq_pow_add_inv_pow {K : Type*} [Field K] [CharP K 2]
    (t : K) (ht : t ≠ 0) (n : ℕ) :
    (t + t⁻¹) * eval₂ (ZMod.castHom (dvd_refl 2) K) (t + t⁻¹) (fib n) =
      t ^ n + (t⁻¹) ^ n := by
  let x := t + t⁻¹
  let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
  change x * eval₂ f x (fib n) = t ^ n + (t⁻¹) ^ n
  induction n using Nat.twoStepInduction with
  | zero => simp [fib_zero, CharTwo.add_self_eq_zero]
  | one => simp [fib_one, x]
  | more n ih ih1 =>
      rw [fib_add_two, eval₂_add, eval₂_mul, eval₂_X]
      rw [mul_add, ih1, ih]
      exact laurent_step t ht n

/-- Power-of-two factorization of Fibonacci polynomials over `ZMod 2`.
This holds for any `b`, in particular for odd `b` as in Hunziker,
Machiavelo, and Park, Lemma 2.6. -/
theorem fib_pow_two_mul (b k : ℕ) :
    fib (2 ^ k * b) = X ^ (2 ^ k - 1) * (fib b) ^ (2 ^ k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hp : 0 < 2 ^ k := pow_pos (by norm_num) _
    have hindex : 2 ^ (k + 1) * b = 2 * (2 ^ k * b) := by ring
    have hexp : 1 + (2 ^ k - 1) * 2 = 2 ^ (k + 1) - 1 := by
      rw [pow_succ]
      omega
    rw [hindex, fib_double, ih, mul_pow, ← pow_mul, ← pow_mul]
    calc
      X * (X ^ ((2 ^ k - 1) * 2) * fib b ^ (2 ^ k * 2)) =
          X ^ (1 + (2 ^ k - 1) * 2) * fib b ^ (2 ^ k * 2) := by
        rw [pow_add, pow_one]
        ring
      _ = X ^ (2 ^ (k + 1) - 1) * fib b ^ (2 ^ (k + 1)) := by
        rw [hexp, pow_succ]

/-- The polynomial at index `n + 1` is monic of degree `n`. -/
theorem fib_succ_isMonicOfDegree (n : ℕ) :
    (fib (n + 1)).IsMonicOfDegree n := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simpa using (isMonicOfDegree_X (ZMod 2))
  | more n ih ih1 =>
      have hrec : fib (n + 2 + 1) = X * fib (n + 1 + 1) + fib (n + 1) := by
        simpa [show n + 2 + 1 = n + 1 + 2 by omega] using fib_add_two (n + 1)
      rw [hrec]
      have hm : (fib (n + 1)).natDegree < 1 + (n + 1) := by
        rw [ih.natDegree_eq]
        omega
      simpa only [show 1 + (n + 1) = n + 2 by omega] using
        ((isMonicOfDegree_X (ZMod 2)).mul ih1).add_right hm

theorem fib_succ_ne_zero (n : ℕ) : fib (n + 1) ≠ 0 :=
  (fib_succ_isMonicOfDegree n).ne_zero

/-- A grid with no rows has predicted nullity zero. -/
@[simp] theorem gcdDegree_zero_left (m : ℕ) : gcdDegree 0 m = 0 := by
  simp [gcdDegree]

/-- A grid with no columns has predicted nullity zero. -/
@[simp] theorem gcdDegree_zero_right (n : ℕ) : gcdDegree n 0 = 0 := by
  simp [gcdDegree]

end GridFibonacci
