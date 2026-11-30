import LightsOut.GridFibonacciPolynomial

/-! The Fibonacci-polynomial Laurent identity from Hunziker, Machiavelo, and
Park (2004), *Chebyshev polynomials over finite fields and reversibility of
σ-automata on square grids*, Proposition 2.3. -/

namespace GridFibonacci

open Polynomial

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

end GridFibonacci
