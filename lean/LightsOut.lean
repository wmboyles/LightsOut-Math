import LightsOut.ExternalResults.LiftingTheExponent
import LightsOut.ExternalResults.RamanujanSum
import LightsOut.GridFive
import LightsOut.GridClicks
import LightsOut.GridFibonacci
import LightsOut.GridFibonacciCertificates
import LightsOut.GridFibonacciFiniteGCD
import LightsOut.GridFibonacciFiniteRank
import LightsOut.GridSmallFibonacci
import LightsOut.GridFibonacciRoots
import LightsOut.GridFibonacciRank
import LightsOut.GridNullityClicks
import LightsOut.GridNullityExact
import LightsOut.GridNullityRecurrence
import LightsOut.GridNullityValues
import LightsOut.GridNullityTwentySix
import LightsOut.FieldExtensionDegree
import LightsOut.FieldTraceRoots
import LightsOut.MostClicks
import LightsOut.PrimeMad
import LightsOut.PrimePowerEndpoint
import LightsOut.PrimePowerOrder
import LightsOut.SignedOrder
import LightsOut.SignedOrderPrimePower
import LightsOut.PrimePowerStabilization
import LightsOut.FiniteSupportStabilization
import LightsOut.WagstaffGeometry

/-! Import foundational, grid, Fibonacci-polynomial root, rank, and small-gcd
results, odd-grid nullity and divisibility, Ore-gcd, LTE, prime-power orders,
signed order, field-extension degrees and traces, prime-power and
finite-support stabilization, and MCP results.
The known Wieferich-prime cases follow from the trace–norm exclusions in
`LightsOut.PrimePowerEndpoint`.

The section below restates the major definitions and theorems of the
formalization in one place so their types and compilation can be inspected
directly. -/

namespace LightsOut

open Polynomial GridFibonacci LightsOutNumberTheory

/-! ### 1. Graph Nullity, Square Grids, and Even Dominating Sets -/

/-- Graph nullity is the dimension over `𝔽₂` (`ZMod 2`) of `ker Φ_G`. -/
theorem nullity_def {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] :
    nullity G = Module.finrank (ZMod 2) (Φ G).ker :=
  rfl
#print axioms nullity_def

/-- For an `n × n` square grid, `d(n)` (`nullitySquare n`) is the dimension
over `𝔽₂` of the kernel of the grid Lights Out operator `gridPhi n n`. -/
theorem nullitySquare_def (n : ℕ) :
    nullitySquare n = Module.finrank (ZMod 2) (gridPhi n n).ker :=
  rfl
#print axioms nullitySquare_def

/-- Elements of `ker Φ_G` correspond exactly to even dominating sets of `G`. -/
theorem ker_iff_evenDominatingSet {V : Type*} [Fintype V] [DecidableEq V]
    (G : SimpleGraph V) [DecidableRel G.Adj] (S : State V) :
    pressedValue S ∈ (Φ G).ker ↔ evenDominatingSet G S :=
  mem_ker_iff_evenDominatingSet G S
#print axioms ker_iff_evenDominatingSet

/-! ### 2. Sutner's Fibonacci-Polynomial GCD Formula and Grid Tiling -/

/-- By definition, `gcdDegree n m = deg gcd(f_{n+1}(X), f_{m+1}(X + 1))` over `𝔽₂`. -/
theorem gcdDegree_def (n m : ℕ) :
    GridFibonacci.gcdDegree n m =
      (gcd (fib (n + 1)) ((fib (m + 1)).comp (X + 1))).natDegree :=
  rfl
#print axioms gcdDegree_def

/-- Sutner's formula: `d(n) = deg gcd(f_{n+1}(X), f_{n+1}(X + 1))` over `𝔽₂`. -/
theorem nullitySquare_eq_deg_gcd_fib (n : ℕ) :
    nullitySquare n = GridFibonacci.gcdDegree n n :=
  nullitySquare_eq_fibonacci_gcd_degree n
#print axioms nullitySquare_eq_deg_gcd_fib

/-- Geometric reflected-tiling bound for rectangular grids:
`d(n, m) ≤ d((n + 1)k₁ - 1, (m + 1)k₂ - 1)` for `k₁, k₂ > 0`. -/
theorem nullityGrid_tiling_mono (n m k₁ k₂ : ℕ) (hk₁ : 0 < k₁) (hk₂ : 0 < k₂) :
    nullityGrid n m ≤ nullityGrid (tiledSize n k₁) (tiledSize m k₂) :=
  nullityGrid_le_tiled n m k₁ k₂ hk₁ hk₂
#print axioms nullityGrid_tiling_mono

/-- Tiling monotonicity in `nk - 1` form: `d(n - 1) ≤ d(nk - 1)`
(and more generally for rectangular grids). -/
theorem nullityGrid_mul_sub_one_mono (n m k l : ℕ)
    (hn : 0 < n) (hm : 0 < m) (hk : 0 < k) (hl : 0 < l) :
    nullityGrid (n - 1) (m - 1) ≤ nullityGrid (n * k - 1) (m * l - 1) :=
  nullityGrid_mul_sub_one_ge_via_fibonacci n m k l hn hm hk hl
#print axioms nullityGrid_mul_sub_one_mono

theorem nullitySquare_mul_sub_one_mono (n k : ℕ) (hn : 0 < n) (hk : 0 < k) :
    nullitySquare (n - 1) ≤ nullitySquare (n * k - 1) :=
  nullitySquare_mul_sub_one_ge_via_fibonacci n k hn hk
#print axioms nullitySquare_mul_sub_one_mono

/-! ### 3. Parity, Divisibility, and Sutner's Conjecture -/

/-- For every `n`, `d(n)` is even. -/
theorem nullitySquare_is_even (n : ℕ) :
    Even (nullitySquare n) :=
  GridNullityValues.nullitySquare_even n
#print axioms nullitySquare_is_even

/-- Whenever `n` is even, `d(n)` is divisible by `4`. -/
theorem nullitySquare_dvd_four_of_even (n : ℕ) (hn : Even n) :
    4 ∣ nullitySquare n :=
  GridNullityValues.nullitySquare_even_side_dvd_four n hn
#print axioms nullitySquare_dvd_four_of_even

/-- Resolution of Sutner's conjecture:
`d(2n + 1) = 2 d(n) + (if 3 ∣ n + 1 then 2 else 0)`. -/
theorem sutner_conjecture_odd_recurrence (n : ℕ) :
    nullitySquare (2 * n + 1) =
      2 * nullitySquare n + if 3 ∣ n + 1 then 2 else 0 :=
  nullitySquare_odd_recurrence n
#print axioms sutner_conjecture_odd_recurrence

/-- Two-adic reduction: for odd `b`,
`d(2^s b - 1) = 2^s d(b - 1) + (if 3 ∣ b then 2(2^s - 1) else 0)`. -/
theorem nullitySquare_two_adic_formula (b s : ℕ) (hb : Odd b) :
    nullitySquare (2 ^ s * b - 1) =
      2 ^ s * nullitySquare (b - 1) +
        if 3 ∣ b then 2 * (2 ^ s - 1) else 0 :=
  nullitySquare_two_adic b s hb
#print axioms nullitySquare_two_adic_formula

/-! ### 4. The Most Clicks Problem (MCP) for Nullity-Two Grids -/

/-- If `d(6k - 1) = 2` (`k > 0`), then `MCP(6k - 1) = 26k² - 12k + 1`. -/
theorem mcp_six_mul_sub_one_of_nullity_two (k : ℕ) (hk : 0 < k)
    (hnullity : nullitySquare (6 * k - 1) = 2) :
    MCP (gridGraph (6 * k - 1) (6 * k - 1)) = 26 * k ^ 2 - 12 * k + 1 :=
  MCP_grid_6k_sub_one_eq_of_nullity_two k hk hnullity
#print axioms mcp_six_mul_sub_one_of_nullity_two

/-- Complete characterization of nullity-two square grids: every square grid
with `d(n) = 2` has `n = 6k - 1` (`k > 0`) and `MCP(n) = 26k² - 12k + 1`. -/
theorem mcp_of_nullity_two (n : ℕ) (hnullity : nullitySquare n = 2) :
    ∃ k : ℕ, 0 < k ∧ n = 6 * k - 1 ∧
      MCP (gridGraph n n) = 26 * k ^ 2 - 12 * k + 1 :=
  MCP_grid_of_nullity_two n hnullity
#print axioms mcp_of_nullity_two

/-! ### 5. Impossible Nullities (`d(n) ≠ 26` and Infinite Family) -/

/-- `d(n) = 26` is impossible for every `n`. -/
theorem nullitySquare_ne_26 (n : ℕ) :
    nullitySquare n ≠ 26 :=
  nullitySquare_ne_twentySix n
#print axioms nullitySquare_ne_26

/-- `26` is the smallest unattained even nullity. -/
theorem least_unattained_even_nullity_is_26 :
    IsLeast {k : ℕ | Even k ∧ ∀ n : ℕ, nullitySquare n ≠ k} 26 :=
  twentySix_isLeast_unattained_even
#print axioms least_unattained_even_nullity_is_26

/-- The infinite family `2^t * 28 - 2` (`26, 54, 110, 222, 446, ...`) is
unattained by `d(n)`. -/
theorem nullitySquare_ne_twentySix_family (t n : ℕ) :
    nullitySquare n ≠ 2 ^ t * 28 - 2 :=
  twentySix_unattained_family t n
#print axioms nullitySquare_ne_twentySix_family

/-! ### 6. Prime-Power and Finite-Support Stabilization -/

/-- Theorem 4.12 (`primePowerStabilization`): for an odd prime `p` and
`c = v_p(2^(ord_p(2)) - 1)`, `d(p^k - 1) = d(p^c - 1)` for all `k ≥ c`. -/
theorem prime_power_stabilization {p k : ℕ} (hp : p.Prime) (hodd : Odd p)
    (hk : padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ≤ k) :
    let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
    nullitySquare (p ^ k - 1) = nullitySquare (p ^ c - 1) :=
  nullitySquare_prime_pow_eq_plateau hp hodd hk
#print axioms prime_power_stabilization

/-- Corollary 4.13 (`pk-1Equalsp-1`): for every non-Wieferich prime `p`
and `k ≥ 1`, `d(p^k - 1) = d(p - 1)`. -/
theorem prime_power_eq_of_not_wieferich {p k : ℕ}
    (hp : p.Prime) (hnot : ¬IsWieferichPrime p) (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) :=
  nullitySquare_prime_pow_eq_of_not_wieferich hp hnot hk
#print axioms prime_power_eq_of_not_wieferich

/-- Corollary 4.14 (`pk-1Equalsp-1Wieferich`): for the two known Wieferich
primes `1093` and `3511` and all `k ≥ 1`,
`d(1093^k - 1) = 0 ∧ d(3511^k - 1) = 0`. -/
theorem prime_power_wieferich_1093_3511 (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (1093 ^ k - 1) = 0 ∧ nullitySquare (3511 ^ k - 1) = 0 :=
  nullitySquare_wieferich_1093_3511 k hk
#print axioms prime_power_wieferich_1093_3511

/-- Combined prime-power stabilization: `d(p^k - 1) = d(p - 1)` for every
non-Wieferich prime and for the two known Wieferich primes `1093` and `3511`. -/
theorem prime_power_eq_of_not_wieferich_or_known {p k : ℕ}
    (hp : p.Prime)
    (hcase : ¬IsWieferichPrime p ∨ p = 1093 ∨ p = 3511)
    (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) :=
  nullitySquare_prime_pow_eq_of_not_wieferich_or_known hp hcase hk
#print axioms prime_power_eq_of_not_wieferich_or_known

/-- Corollary 4.16 (`d2p-1`): explicit formula for `d(2^n p^m - 1)` when `p`
is an odd non-Wieferich prime or `p ∈ {1093, 3511}`. -/
theorem nullitySquare_two_pow_mul_prime_pow_formula {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hcase : ¬IsWieferichPrime p ∨ p = 1093 ∨ p = 3511)
    (n m : ℕ) :
    nullitySquare (2 ^ n * p ^ m - 1) =
      if m = 0 then 0
      else if p = 3 then 2 ^ (n + 1) - 2
      else 2 ^ n * nullitySquare (p - 1) :=
  nullitySquare_two_pow_mul_prime_pow hp hodd hcase n m
#print axioms nullitySquare_two_pow_mul_prime_pow

/-- For every `k ≥ 1`, `d(2 * 3^k - 1) = 2` (resolving Conjecture 5.1 of
`nullity2.tex` / Conjecture 4.1 of `nullity_2n+1.tex`). -/
theorem nullitySquare_two_mul_three_pow (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (2 * 3 ^ k - 1) = 2 :=
  nullitySquare_two_mul_three_pow_sub_one k hk
#print axioms nullitySquare_two_mul_three_pow

/-- Theorem 4.17 (`dp-1isZero`): if `p ≡ 3 (mod 4)` is prime and
`ord_p(2) ∈ {p - 1, (p - 1) / 2}`, then `d(p - 1) = 0`. -/
theorem nullitySquare_prime_sub_one_zero {p : ℕ}
    (hp : p.Prime) (hp4 : p % 4 = 3)
    (hord : orderOf (2 : ZMod p) = p - 1 ∨
      orderOf (2 : ZMod p) = (p - 1) / 2) :
    nullitySquare (p - 1) = 0 :=
  nullitySquare_prime_sub_one_eq_zero_of_orderOf hp hp4 hord
#print axioms nullitySquare_prime_sub_one_zero

/-- Theorem 4.20 (`finiteSupportTruncation`): for any finite set `S` of odd
primes and `N` supported on `S`, `d(N - 1) = d(N^♭ - 1)`. -/
theorem finite_support_truncation {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {N : ℕ} (hsupp : IsSupportedOn S N) :
    nullitySquare (N - 1) = nullitySquare (sTruncation S N - 1) :=
  nullitySquare_eq_sTruncation hS_prime hS_odd hsupp
#print axioms finite_support_truncation

/-- Corollary 4.21 (`Eventual Consistency`): for every odd positive integer
`A`, there exists `k₀` (`eventualExponent A`) such that
`d(A^k - 1) = d(A^(k₀) - 1)` for all `k ≥ k₀`. -/
theorem eventual_consistency (A : ℕ) (hA_odd : Odd A) :
    ∃ k₀ : ℕ, ∀ k : ℕ, k₀ ≤ k →
      nullitySquare (A ^ k - 1) = nullitySquare (A ^ k₀ - 1) :=
  exists_nullitySquare_pow_stabilization A hA_odd
#print axioms eventual_consistency

end LightsOut
