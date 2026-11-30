import Mathlib.FieldTheory.Separable
import LightsOut.ExternalResults.FibonacciDoubling

/-! Square-freeness from Hunziker, Machiavelo, and Park,
"Chebyshev polynomials over finite fields and reversibility of σ-automata
on square grids", *Theoretical Computer Science* 320 (2004), Proposition 2.11. -/

namespace GridFibonacci

open Polynomial

/-- The square root of an odd-indexed Fibonacci polynomial is square-free. -/
theorem fib_odd_square_root_squarefree (n : ℕ) :
    Squarefree (fib (n + 1) + fib n) := by
  -- The derivative of either parity case is the square of one of two coprime
  -- consecutive Fibonacci polynomials.
  have squarefree_of_coprime (p q : (ZMod 2)[X]) (h : IsCoprime p q) :
      Squarefree (p ^ 2 + (X + 1) * q ^ 2) := by
    apply Separable.squarefree
    change IsCoprime _ (derivative _)
    have hsq (r : (ZMod 2)[X]) : derivative (r ^ 2) = 0 := by
      simp [derivative_sq, CharTwo.two_eq_zero]
    simp only [derivative_add, derivative_mul, hsq, derivative_X, derivative_one,
      add_zero, one_mul, mul_zero, zero_add]
    exact (h.pow : IsCoprime (p ^ 2) (q ^ 2)).add_mul_right_left (X + 1)
  rcases Nat.even_or_odd n with ⟨k, hk⟩ | ⟨k, hk⟩
  · rw [show n = 2 * k by omega, fib_double_add_one, fib_double]
    simpa only [add_mul, one_mul, add_assoc, add_comm, add_left_comm] using
      squarefree_of_coprime _ _ (fib_succ_isCoprime k)
  · rw [show n = 2 * k + 1 by omega, show 2 * k + 1 + 1 = 2 * (k + 1) by omega,
      fib_double, fib_double_add_one]
    simpa only [add_mul, one_mul, add_assoc, add_comm, add_left_comm] using
      squarefree_of_coprime _ _ (fib_succ_isCoprime k).symm

/-- Lemma 1.5 of `finite_fields.tex`: every odd-indexed Fibonacci polynomial
is the square of a square-free polynomial. -/
theorem fib_odd_square_squarefree (n : ℕ) :
    ∃ p : (ZMod 2)[X], Squarefree p ∧ fib (2 * n + 1) = p ^ 2 :=
  ⟨_, fib_odd_square_root_squarefree n, fib_odd_square n⟩

/-- The square-free square decomposition at any odd index. -/
theorem fib_square_of_odd (n : ℕ) (hn : Odd n) :
    ∃ p : (ZMod 2)[X], Squarefree p ∧ fib n = p ^ 2 := by
  obtain ⟨k, hk⟩ := hn
  have he : n = 2 * k + 1 := by omega
  rw [he]
  exact fib_odd_square_squarefree k

end GridFibonacci
