import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Data.Set.Finite.Basic
import LightsOut.ExternalResults.PlaneCurvePointAvoiding
import LightsOut.Board.Grid
import LightsOut.Nullity.FourFifths
import LightsOut.Clicks.Basic
import LightsOut.NumberTheory.FiveTermSlopes
import LightsOut.NumberTheory.PairSums
import LightsOut.NumberTheory.PrimeMad
import LightsOut.NumberTheory.PrimePowerStabilization
import LightsOut.NumberTheory.SignedCube
import LightsOut.NumberTheory.WagstaffGeometry

/-! Open problems and results not yet formalized here from
`tex/conjectures/conjectures.tex`, and the minimal statements they reduce to.

**Statements about `d(n)` and `MCP(n)`**, in the second section below:
* `wieferichEndpoint`: `d(p^k - 1) = d(p - 1)` for every prime `p > 5` and
  `k ≥ 1`; reduced by `fiveTermEndpointLemma` to a first failure, which
  the pair-sum bound forces onto the Wieferich plateau.
* `primeMadArithmeticCriterion` and `infinitelyManyPrimeMadNumbers`: the primes
  `p` with `d(p - 1) > 0`; `infinitelyManyPrimeMadNumbers` is proved from
  `infinitelyManyFermatMersenneOrWagstaffPrimes` (and the drop-in `Stacks`
  plane-curve theorem in `ExternalResults/PlaneCurvePointAvoiding.lean`).
* `nullityFourFifthsBound`: `5 d(n) ≤ 4 (n + 1)`, with equality exactly at
  `n = 5 · 2^k - 1`; proved from `nullityFourFifthsOddPart`.
* `nullityRecordHolders`: the side lengths that set nullity records.
* `finitelyManyImpossibleNullitySeeds`: only finitely many unattained even
  nullities are not inherited from a smaller one by doubling.
* `empiricalMCPFits` and `higherNullityMCP`: the former Most Clicks Problem
  conjectures, settled by an external Lean proof and its consequences; see
  the status note for references.

**Minimal statements**, in the first section below because Lean requires them
to be declared before the results proved from them:
* `fiveTermEndpointResidualCase`: exclude a normalized five-term relation
  surviving the pair-sum, signed-cube and slope tests.
* `nullityFourFifthsOddPart`: the `4/5` bound for odd `n + 1`, equivalently a
  point count on an elliptic curve over `𝔽̄₂`.
* `infinitelyManyFermatMersenneOrWagstaffPrimes`: infinitude of primes in the
  union of the Fermat, Mersenne, and Wagstaff families.

This file contains statements not proved within this repository and results that
use them, including applications of the Stacks placeholder. The main `LightsOut`
module does not import this file or that placeholder. -/

namespace LightsOut.Conjectures

/-! ## Minimal statements -/

/-! ### Five-term relations at the Wieferich endpoint -/

/-- Every solution at level `j` already has both coordinates in `μ_p`. -/
def FiveTermDescentAt (K : Type*) [Field K] (p j : ℕ) : Prop :=
  ∀ u v : K, u ^ (p ^ j) = 1 → v ^ (p ^ j) = 1 →
    (u + u⁻¹) + 1 = v + v⁻¹ → u ^ p = 1 ∧ v ^ p = 1

open LightsOutNumberTheory in
open scoped Classical in
/-- Exclude a first failure at `N = p^j`, normalized to `(θ, θ^s)`.
For `f = ord_p(2)`, `SignedPairSumBound.prime_power_restrictions` recovers
`p > 5`, `j ≤ v_p(2^f - 1)`, `3 ∤ f` and `v₂(f) ≠ 2`. Together with `hcube`,
`two_depth_le_three_depth_of_signed_cube_of_small_order` gives `f > 18144`
when `3` is a signed power of two modulo `p`.

If `s² = -1`, the fraction bound holds automatically. Otherwise `s` must
be outside the signed powers and pass the fraction test. The bound implies
`ρ₂(p) ≤ s` by taking `s/1`. A signed slope forces `8 ∣ f` by
`eight_dvd_orderOf_of_signed_sq_eq_neg_one`. Mixed orders are allowed. -/
theorem fiveTermEndpointResidualCase {K : Type*} [Field K] [CharP K 2]
    {p j : ℕ} (hp : p.Prime) (hodd : Odd p) (hj : 2 ≤ j)
    (hpairs : SignedPairSumBound (p ^ j) (Odd.pow hodd))
    (hcube : IsSignedPowerOfTwo (3 : ZMod p) → 2 * padicValNat p (3 ^ (p - 1) - 1) < j)
    (hprev : FiveTermDescentAt K p (j - 1))
    {θ : K} (hθ : orderOf θ = p ^ j) (s : ℕ) (hhalf : 2 * s < p ^ j)
    (hslope : (s : ZMod (p ^ j)) ^ 2 ≠ -1 →
      ¬IsSignedPowerOfTwo (s : ZMod (p ^ j)) ∧
        SlopeHeightBound (p ^ j) s (signedOrder 2 p (Nat.coprime_two_left.mpr hodd)))
    (hmult : ∀ m : ℕ, 1 < m → Odd m → IsSignedPowerOfTwo (m : ZMod (p ^ j)) →
      let ρ := signedOrder 2 p (Nat.coprime_two_left.mpr hodd)
      (if IsSignedPowerOfTwo (s : ZMod (p ^ j)) then ρ else 2 * ρ) < m)
    (hrel : (1 : K) + θ + θ⁻¹ + θ ^ s + (θ ^ s)⁻¹ = 0) : False := by
  sorry

open LightsOutNumberTheory in
private theorem fiveTermDescentOfResidualCase (K : Type*) [Field K] [CharP K 2]
    {p : ℕ} (hp : p.Prime) (hodd : Odd p) (j : ℕ) : FiveTermDescentAt K p j := by
  induction j with
  | zero =>
    intro u v hu hv _
    simp only [pow_zero, pow_one] at hu hv
    simp [hu, hv]
  | succ j ih =>
    intro u v hu hv h
    by_cases hj : j = 0
    · simpa only [hj, zero_add, pow_one] using And.intro hu hv
    -- If either coordinate is new, use it as the primitive generator.
    have descend (x y : K) (hx : x ^ (p ^ (j + 1)) = 1) (hy : y ^ (p ^ (j + 1)) = 1)
        (hxy : (x + x⁻¹) + 1 = y + y⁻¹) : x ^ (p ^ j) = 1 := by
      by_contra hnew
      have : Fact p.Prime := ⟨hp⟩
      have hxord : orderOf x = p ^ (j + 1) := orderOf_eq_prime_pow hnew hx
      have hj2 : 2 ≤ j + 1 := by omega
      have hpairs := card_signedPowerResidues_add_eq_le
        (Nat.one_lt_pow (Nat.succ_ne_zero j) hp.one_lt) (Odd.pow hodd) hx hy
        (fun _ hx' _ => hxord ▸ orderOf_dvd_of_pow_eq_one hx')
        (by rw [← hxy, ← add_assoc, CharTwo.add_self_eq_zero, zero_add])
      obtain ⟨hp5, hc, _, _⟩ := hpairs.prime_power_restrictions hp hodd hj2
      have hcube : IsSignedPowerOfTwo (3 : ZMod p) →
          2 * padicValNat p (3 ^ (p - 1) - 1) < j + 1 := by
        rintro ⟨r, hr⟩
        exact lt_of_not_ge fun hkb => not_five_term_of_signed_cube hp hp5 (Nat.succ_pos j)
          hc hkb hr hx hy hxy
      have hN : 3 < p ^ (j + 1) := lt_of_lt_of_le (by omega : 3 < p)
        (Nat.le_self_pow (Nat.succ_ne_zero j) p)
      obtain ⟨s, _, hhalf, hrel⟩ :=
        exists_normalized_five_term_slope hN (Odd.pow hodd) hxord hy hxy
      have htrace : reciprocalSum x + 1 = reciprocalSum (x ^ s) := by
        apply CharTwo.add_eq_zero.mp
        unfold reciprocalSum
        linear_combination hrel
      have hρ := signedOrder_two_prime_pow_eq hp hodd (Nat.succ_pos j)
      rw [Nat.sub_eq_zero_of_le hc, pow_zero, mul_one] at hρ
      refine fiveTermEndpointResidualCase hp hodd hj2 hpairs hcube ih hxord s hhalf ?_ ?_ hrel
      · intro hne
        refine ⟨fun hs => hne (sq_eq_neg_one_of_five_term_signed_slope hp hodd
          (Nat.succ_pos j) hxord htrace hs), ?_⟩
        rw [← hρ]
        exact signedOrder_le_max_of_five_term_slope (by omega) (Odd.pow hodd) hxord htrace
      · intro m hm hmo hmul ρ
        have hbound := signedOrder_lt_odd_multiplier_of_five_term (Odd.pow hodd) hxord htrace
          m hm hmo hmul
        rw [hρ] at hbound
        split
        · exact hbound.1
        · exact hbound.2 ‹_›
    exact ih u v (descend u v hu hv h)
      (descend v u hv hu (CharTwo.add_eq_iff_eq_add.mp h).symm) h

/-- The five-term endpoint lemma (`thm:endpoint-equivalence` of
`five_term_plateau.tex`): at the Wieferich depth `c = v_p(2^(ord_p(2)) - 1)`,
a reciprocal five-term relation among `p^c`-th roots of unity can only involve
exponents divisible by `p^(c - 1)`. Induction reduces this to
`fiveTermEndpointResidualCase` at the first failing level. -/
theorem fiveTermEndpointLemma {K : Type*} [Field K] [CharP K 2]
    {p : ℕ} (hp : p.Prime) (hp5 : 5 < p)
    (hc : 2 ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    {θ : K}
    (hθ : orderOf θ = p ^ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (a b : ℤ)
    (hrel : (1 : K) + θ ^ a + θ ^ (-a) + θ ^ b + θ ^ (-b) = 0) :
    ((p ^ (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1) : ℕ) : ℤ) ∣ a ∧
      ((p ^ (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1) : ℕ) : ℤ) ∣ b := by
  have hroot (n : ℤ) :
      (θ ^ n) ^ (p ^ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)) = 1 := by
    rw [← hθ, ← zpow_natCast, ← zpow_mul, mul_comm, zpow_mul, zpow_natCast,
      pow_orderOf_eq_one, one_zpow]
  have hrel' : (θ ^ a + (θ ^ a)⁻¹) + 1 = θ ^ b + (θ ^ b)⁻¹ := by
    rw [← zpow_neg, ← zpow_neg]
    exact CharTwo.add_eq_zero.mp (by linear_combination hrel)
  obtain ⟨ha, hb⟩ := fiveTermDescentOfResidualCase K hp (hp.odd_of_ne_two (by omega)) _
    (θ ^ a) (θ ^ b) (hroot a) (hroot b) hrel'
  exact ⟨(LightsOutNumberTheory.zpow_pow_prime_eq_one_iff hp (by omega) hθ a).mp ha,
    (LightsOutNumberTheory.zpow_pow_prime_eq_one_iff hp (by omega) hθ b).mp hb⟩

/-! ### The odd-part `4/5` bound -/

/-- Odd-part form of the `4/5` bound (`thm:reduction` of `upper_bound.tex`): for odd `b`,
`5 G(b) ≤ 4 b` with `G(b) = d(b - 1) + 2 [3 ∣ b]`, and `5 d(b - 1) = 4 b` only for `b = 5`.
By `thm:curve`, `2 G(b)` is the number of points `(t, s) ∈ μ_b × μ_b` on the elliptic curve
`t + t⁻¹ + s + s⁻¹ = 1` over `𝔽̄₂`. The manuscript proves the bound for `b = 2^r ± 1`, for
`b` large relative to `2^(ord_b(2) / 2)`, and by computation for `b ≤ 10^5`; none of those
cases is formalized here. -/
theorem nullityFourFifthsOddPart (b : ℕ) (hb : Odd b) :
    5 * (nullitySquare (b - 1) + if 3 ∣ b then 2 else 0) ≤ 4 * b ∧
      (5 * nullitySquare (b - 1) = 4 * b → b = 5) := by
  sorry

/-! ### Infinitude of Fermat, Mersenne, or Wagstaff primes -/

/-- Infinitely many primes belong to the union of the Fermat (`2^(2^k) + 1`),
Mersenne (`2^r - 1`), and Wagstaff (`(2^r + 1) / 3`, `Odd r`) families. The
algebraic-geometry point-existence input for the Wagstaff family is isolated in
`LightsOut/ExternalResults/PlaneCurvePointAvoiding.lean` as the exact drop-in
statement `MvPolynomial.exists_eval_eq_zero_and_eval_ne_zero_of_irreducible_map_algebraicClosure`
from `AxiomMath/Stacks` (`StacksFrontier.RingTheory.Polynomial.PlaneCurvePointAvoiding`);
for the broader unbounded-cofactor reduction (`16 (M / p)⁴ ≤ 2^r` for
`M = 2^r ± 1`), see `LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_large_torus_divisors`.
By `LightsOutNumberTheory.signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos`,
every prime with `d(p - 1) > 0` must satisfy `ρ₂(p)² < p`. -/
theorem infinitelyManyFermatMersenneOrWagstaffPrimes :
    {p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ (∃ r : ℕ, p = 2 ^ r - 1) ∨
        ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1)}.Infinite := by
  sorry

/-! ## Conjectures about `d(n)` and `MCP(n)` -/

/-! ### Prime-power stabilization -/

/-- Wieferich endpoint conjecture (`conj:prime-power`): prime-power stabilization
for every prime greater than five, reduced to `fiveTermEndpointLemma`. -/
theorem wieferichEndpoint (p k : ℕ) (hp : p.Prime) (hp5 : 5 < p) (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  refine LightsOutNumberTheory.nullitySquare_prime_pow_eq_of_five_term_endpoint hp
    (hp.odd_of_ne_two (by omega)) (fun θ hθ a b hrel => ?_) hk
  by_cases hc : 2 ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
  · exact fiveTermEndpointLemma hp hp5 hc hθ a b hrel
  · rw [show padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1 = 0 by omega, pow_zero,
      Nat.cast_one]
    exact ⟨one_dvd a, one_dvd b⟩

/-! ### Prime mad numbers -/

open LightsOutNumberTheory in
/-- The Stacks plane-curve theorem supplies nontrivial Wagstaff torus points
for every sufficiently large odd exponent. -/
theorem _root_.LightsOutNumberTheory.exists_wagstaffCurveHasNontrivialPoint_cutoff :
    ∃ cutoff : ℕ, ∀ r ≥ cutoff, Odd r → WagstaffCurveHasNontrivialPoint r :=
  exists_wagstaffCurveHasNontrivialPoint_cutoff_of_plane_point_avoiding
    (MvPolynomial.exists_eval_eq_zero_and_eval_ne_zero_of_irreducible_map_algebraicClosure 12 4)

open LightsOutNumberTheory in
/-- The Stacks-based cutoff also gives a point without the nontriviality conditions. -/
theorem _root_.LightsOutNumberTheory.exists_wagstaffCurveHasPoint_cutoff :
    ∃ cutoff : ℕ, ∀ r ≥ cutoff, Odd r → WagstaffCurveHasPoint r := by
  obtain ⟨cutoff, hcutoff⟩ := exists_wagstaffCurveHasNontrivialPoint_cutoff
  exact ⟨cutoff, fun r hr ho => by
    obtain ⟨x, y, hx, hy, _, _, he⟩ := hcutoff r hr ho
    exact ⟨x, y, hx, hy, he⟩⟩

open LightsOutNumberTheory in
/-- Eventual positive nullity for odd-exponent Wagstaff numbers, including composites,
using the Stacks plane-curve theorem. -/
theorem _root_.LightsOutNumberTheory.exists_wagstaff_nullitySquare_pos_cutoff :
    ∃ cutoff : ℕ, ∀ r ≥ cutoff, Odd r → 0 < nullitySquare ((2 ^ r + 1) / 3 - 1) := by
  obtain ⟨cutoff, hcutoff⟩ := exists_wagstaffCurveHasNontrivialPoint_cutoff
  exact ⟨cutoff, fun r hr ho =>
    nullitySquare_wagstaff_pos_of_nontrivial_point ho (hcutoff r hr ho)⟩

open LightsOutNumberTheory in
/-- Infinitely many primes in the union of the Fermat, Mersenne, and Wagstaff
families imply infinitely many prime mad numbers, using the Stacks theorem
for the Wagstaff branch. -/
theorem _root_.LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff'
    (h : {p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ (∃ r : ℕ, p = 2 ^ r - 1) ∨
        ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1)}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite :=
  infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff
    exists_wagstaffCurveHasPoint_cutoff h

open LightsOutNumberTheory in
/-- Infinitely many Wagstaff primes imply infinitely many prime mad numbers,
using the Stacks plane-curve theorem. -/
theorem _root_.LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_wagstaff
    (h : {p : ℕ | p.Prime ∧ ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  refine infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff' (h.mono ?_)
  rintro p ⟨hp, hw⟩
  exact ⟨hp, Or.inr (Or.inr hw)⟩

/-- The Stacks-dependent Wagstaff specialization of prime mad infinitude. -/
theorem _root_.LightsOut.prime_mad_infinitude_of_wagstaff
    (h : {p : ℕ | p.Prime ∧ ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite :=
  LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_wagstaff h

/-- Arithmetic characterization (`prob:prime-mad`): supply an explicit number-theoretic
test for the primes with positive nullity. The specification states what the test must
decide; a restatement of the nullity condition is not the intended answer. See
`LightsOutNumberTheory.signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos` for the
necessary condition `ρ₂(p)² < p`. -/
def primeMadArithmeticCriterion :
    { test : ℕ → Bool // ∀ p : ℕ, p.Prime → 3 < p →
      (test p = true ↔ 0 < nullitySquare (p - 1)) } := by
  sorry

/-- Prime infinitude (`conj:prime-mad`): infinitely many primes have positive nullity
at side length `p - 1`. Proved from `infinitelyManyFermatMersenneOrWagstaffPrimes`
via `LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff'`
(which uses only the drop-in `Stacks` plane-curve theorem for the Wagstaff branch;
the Fermat and Mersenne branches need no curve bound at all). -/
theorem infinitelyManyPrimeMadNumbers :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite :=
  LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff'
    infinitelyManyFermatMersenneOrWagstaffPrimes

/-! ### Maximum nullity -/

/-- The `4/5` bound (`conj:four-fifths`) and its exact equality cases. It follows from
`nullityFourFifthsOddPart` by the two-adic reduction `nullitySquare_four_fifths_of_odd`. -/
theorem nullityFourFifthsBound (n : ℕ) (_hn : 1 ≤ n) :
    5 * nullitySquare n ≤ 4 * (n + 1) ∧
      (5 * nullitySquare n = 4 * (n + 1) ↔ ∃ k : ℕ, n = 5 * 2 ^ k - 1) :=
  nullitySquare_four_fifths_of_odd nullityFourFifthsOddPart n

/-- Record holders (`conj:records`): the third family starts at exponent one. -/
theorem nullityRecordHolders :
    {n : ℕ | 0 < n ∧ 0 < nullitySquare n ∧
      ∀ m < n, nullitySquare m < nullitySquare n} =
      Set.range (fun k : ℕ => 5 * 2 ^ k - 1) ∪
        Set.range (fun k : ℕ => 31 * 2 ^ k - 1) ∪
          Set.range (fun k : ℕ => 33 * 2 ^ (k + 1) - 1) := by
  sorry

/-! ### Impossible nullities

The known seeds are `26` and `34`. The finite checks and the field-degree
combination argument leave `988` as the only undecided even nullity through
`1000`; see `tex/conjectures/conjectures.tex` for the reduction to odd
multiples of three and the current evidence. -/

/-- An even value that is never attained as a square-grid nullity. -/
def IsUnattainedEvenNullity (a : ℕ) : Prop :=
  Even a ∧ ∀ n : ℕ, nullitySquare n ≠ a

/-- An unattained even nullity not obtained by iterating `a ↦ 2a + 2`
from a smaller unattained even nullity. -/
def IsImpossibleNullitySeed (a : ℕ) : Prop :=
  IsUnattainedEvenNullity a ∧
    ¬ ∃ b t : ℕ, b < a ∧ 0 < t ∧ IsUnattainedEvenNullity b ∧ a = 2 ^ t * (b + 2) - 2

/-- The finite seed conjecture (`conj:seeds`). -/
theorem finitelyManyImpossibleNullitySeeds :
    {a : ℕ | IsImpossibleNullitySeed a}.Finite := by
  sorry

/-- The stronger possibility (`conj:only-known-seeds`), not assumed above. -/
def OnlyKnownImpossibleNullitySeeds : Prop :=
  {a : ℕ | IsImpossibleNullitySeed a} = ({26, 34} : Set ℕ)

/-! ### The Most Clicks Problem beyond nullity two -/

/-- The Most Clicks Problem value on the square grid of side length `n`. -/
noncomputable def squareMCP (n : ℕ) : ℕ := by
  classical
  exact MCP (gridGraph n n)

/-- An MCP fit with polynomial formula `f` for odd multipliers `q` at a fixed nullity. -/
def MCPFit (nullity base : ℕ) (f : ℤ → ℤ) : Prop :=
  ∀ q : ℕ, Odd q → nullitySquare (base * q - 1) = nullity →
    (squareMCP (base * q - 1) : ℤ) = f q

/-- The five former empirical fits (`thm:mcp-fits`), using the multiplier
`q = (n + 1) / base`. They are proved in the external Lean solution of OEIS
A353071 in `lefttosolve2/open-math-agents` (PR 202610), not imported here. -/
theorem empiricalMCPFits :
    MCPFit 4 5 (fun q => 17 * q ^ 2 - 10 * q) ∧
      MCPFit 6 12 (fun q => 88 * q ^ 2 - 24 * q + 1) ∧
      MCPFit 8 10 (fun q => 60 * q ^ 2 - 20 * q - 3) ∧
      MCPFit 8 17 (fun q => 161 * q ^ 2 - 34 * q - 3) ∧
      MCPFit 10 30 (fun q => 506 * q ^ 2 - 60 * q - 3) := by
  sorry

/-- The former existence question for higher-nullity MCP: give a quasipolynomial
formula on some infinite fixed-nullity family of side lengths `base * q - 1`.
It follows from the external nullity-four formula and `d(5^j - 1) = 4` for
`j ≥ 1`, with base 5 and period one. This consequence is not formalized here. -/
theorem higherNullityMCP :
    ∃ (nullity base period : ℕ) (f : ℕ → Polynomial ℚ),
      4 ≤ nullity ∧ 0 < base ∧ 0 < period ∧
        {q : ℕ | 0 < q ∧ nullitySquare (base * q - 1) = nullity}.Infinite ∧
        ∀ q : ℕ, 0 < q → nullitySquare (base * q - 1) = nullity →
          (squareMCP (base * q - 1) : ℚ) = (f (q % period)).eval (q : ℚ) := by
  sorry

end LightsOut.Conjectures
