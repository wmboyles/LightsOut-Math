import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.Squarefree.Basic
import Mathlib.RingTheory.Polynomial.Content
import LightsOut.Grid

/-! Centralized external assumptions and computational certificates used across
the `LightsOut` formalization.

Every `axiom` in the repository is declared in this file:
1. `GridFibonacci.fib_gcd`: Strong divisibility of Fibonacci polynomials over
   `ZMod 2` (Hunziker, Machiavelo, and Park 2004, Proposition 2.2).
2. `GridFibonacci.fib_odd_square_root_squarefree`: Square-freeness of the
   square root `f_{n+1} + f_n` of `f_{2n+1}` over `ZMod 2`
   (Hunziker, Machiavelo, and Park 2004, Proposition 2.11).
3. `nullityGrid_eq_fibonacci_gcd_degree`: Sutner's rectangular-grid nullity
   formula `d(n, m) = deg gcd(f_{n+1}(X), f_{m+1}(X + 1))` over `ZMod 2`
   (Sutner 2000, Theorem 5.1).
4. `GridFibonacci.exists_pos_fib_dvd`: Existence of a positive Fibonacci rank
   for every nonzero polynomial over `ZMod 2`
   (Hunziker, Machiavelo, and Park 2004, Corollary 2.8).
5. `LightsOutNumberTheory.nullitySquare_1093_sq_sub_one`: Exact computational
   certificate `d(1093² - 1) = 0` for the first known Wieferich prime.
6. `LightsOutNumberTheory.nullitySquare_3511_sq_sub_one`: Exact computational
   certificate `d(3511² - 1) = 0` for the second known Wieferich prime.
-/

namespace GridFibonacci

open Polynomial

/-- Fibonacci polynomials over `ZMod 2`: `f₀ = 0`, `f₁ = 1`, and
`fₙ₊₂ = X * fₙ₊₁ + fₙ`. -/
noncomputable def fib : ℕ → (ZMod 2)[X]
  | 0 => 0
  | 1 => 1
  | n + 2 => X * fib (n + 1) + fib n

/-- The degree predicted for an `n × m` grid by Sutner's gcd formula.
The second polynomial is composed with `X + 1` over `ZMod 2`. -/
noncomputable def gcdDegree (n m : ℕ) : ℕ :=
  (gcd (fib (n + 1)) ((fib (m + 1)).comp (X + 1))).natDegree

/-- **External assumption (not proved in Lean):** strong divisibility of
Fibonacci polynomials over `ZMod 2`, including the cases where an index is zero.

Hunziker, Machiavelo, and Park, "Chebyshev polynomials over finite fields
and reversibility of σ-automata on square grids", *Theoretical Computer
Science* 320 (2004), Proposition 2.2; see also
`finite_fields.tex`, Lemma `FibonacciDivisibility`.
-/
axiom fib_gcd (m n : ℕ) :
    gcd (fib m) (fib n) = fib (Nat.gcd m n)

/-- **External assumption (not proved in Lean):** the explicit square root
of an odd-indexed Fibonacci polynomial is square-free.

Hunziker, Machiavelo, and Park, "Chebyshev polynomials over finite fields
and reversibility of σ-automata on square grids", *Theoretical Computer
Science* 320 (2004), Proposition 2.11; see also `finite_fields.tex`,
Lemma `SquareSquareFree`. The square identity itself is proved in
`GridFibonacci.fib_odd_square`. -/
axiom fib_odd_square_root_squarefree (n : ℕ) :
    Squarefree (fib (n + 1) + fib n)

/-- **External assumption (not proved in Lean):** every nonzero polynomial
over `ZMod 2` divides a Fibonacci polynomial at a positive index.

Hunziker, Machiavelo, and Park, "Chebyshev polynomials over finite fields
and reversibility of σ-automata on square grids", *Theoretical Computer
Science* 320 (2004), Corollary 2.8; see `finite_fields.tex`, Definition 3.5.
The zero polynomial is excluded: `fib n ≠ 0` for `n > 0`. -/
axiom exists_pos_fib_dvd (P : (ZMod 2)[X]) (hP : P ≠ 0) :
    ∃ n : ℕ, 0 < n ∧ P ∣ fib n

end GridFibonacci

/-- **External assumption (not proved in Lean):** Sutner's rectangular-grid
nullity formula over `ZMod 2`.

K. Sutner, "σ-Automata and Chebyshev-Polynomials", *Theoretical Computer
Science* 230 (2000), 49–73. The square-grid specialization is stated as
Theorem 2.1 in W. Boyles, "Resolution to Sutner's Conjecture",
https://arxiv.org/html/2202.09878v3 .
-/
axiom nullityGrid_eq_fibonacci_gcd_degree (n m : ℕ) :
    nullityGrid n m = GridFibonacci.gcdDegree n m

namespace LightsOutNumberTheory

/-- **External computational certificate (not proved in Lean):**
`d(1093² - 1) = 0` for the first known Wieferich prime `p = 1093`.

Verified by exact packed Fibonacci-polynomial GCD in
`code/ai_prototypes/wieferich_check.py` and finite-field search in
`code/ai_prototypes/five_term_char2.py`; see `finite_fields.tex`,
Corollary 4.14 (`pk-1Equalsp-1Wieferich`). -/
axiom nullitySquare_1093_sq_sub_one : nullitySquare (1093 ^ 2 - 1) = 0

/-- **External computational certificate (not proved in Lean):**
`d(3511² - 1) = 0` for the second known Wieferich prime `p = 3511`.

Verified by exact packed Fibonacci-polynomial GCD in
`code/ai_prototypes/wieferich_check.py` and finite-field search in
`code/ai_prototypes/five_term_char2.py`; see `finite_fields.tex`,
Corollary 4.14 (`pk-1Equalsp-1Wieferich`). -/
axiom nullitySquare_3511_sq_sub_one : nullitySquare (3511 ^ 2 - 1) = 0

end LightsOutNumberTheory
