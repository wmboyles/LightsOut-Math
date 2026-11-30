import LightsOut.GridFibonacciPolynomial

/-! Fibonacci-polynomial doubling and the power-of-two factorization in
Hunziker, Machiavelo, and Park (2004), *Chebyshev polynomials over finite fields
and reversibility of σ-automata on square grids*, Lemma 2.6. -/

namespace GridFibonacci

open Polynomial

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

end GridFibonacci
