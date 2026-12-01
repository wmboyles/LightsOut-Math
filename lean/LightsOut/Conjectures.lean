import Mathlib.Algebra.Polynomial.Eval.Defs
import Mathlib.Data.Set.Finite.Basic
import LightsOut.Grid
import LightsOut.MostClicks
import LightsOut.PrimeMad
import LightsOut.WagstaffGeometry

/-! The open problems in `tex/conjectures/conjectures.tex` and outstanding
formalization steps for related results.

These declarations deliberately contain `sorry`. The main `LightsOut` module
does not import this file. -/

namespace LightsOut.Conjectures

/-! ### Prime-power stabilization -/

/-- Wieferich endpoint conjecture (`conj:prime-power`): prime-power stabilization
for every prime greater than five. -/
theorem wieferichEndpoint (p k : ℕ) (hp : p.Prime) (hp5 : 5 < p) (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  sorry

/-! ### Prime mad numbers -/

/-- Remaining formalization step for applying *Button Madness*, Theorem 3.6,
to the Wagstaff family. The geometrically irreducible factor is already
formalized; the remaining goal is the affine plane-curve point estimate from
Aubry–Perret, *A Weil theorem for singular curves*, Corollary 2.5.

The corresponding smooth proper Weil bound in Stacks is
`AlgebraicGeometry.WeilBound.abs_natCard_fieldValuedPoints_sub_le`
([Lean source](https://github.com/AxiomMath/Stacks/blob/012108f61d7f92a6ffc35ec3f263b6da5d438125/StacksFrontier/AlgebraicGeometry/Curves/WeilBound/WeilBound.lean),
used in [Stacks Tag 03W5](https://stacks.math.columbia.edu/tag/03W5)).
Using it here still requires accounting for singularities and points at infinity.

Settling this theorem discharges the hypothesis of
`LightsOutNumberTheory.nullitySquare_wagstaff_pos_of_affine_bound`,
making positive nullity at side length `(2 ^ r + 1) / 3 - 1` unconditional
for every odd `r ≥ 15`. It does not settle the infinitude of Wagstaff primes. -/
theorem wagstaffAffinePointCountBound : LightsOutNumberTheory.WagstaffAffinePointCountBound := by
  apply LightsOutNumberTheory.wagstaffAffinePointCountBound_of_affine_plane_estimate
  sorry

/-- Arithmetic characterization (`prob:prime-mad`): supply an explicit number-theoretic
test for the primes with positive nullity. The specification states what the test must
decide; a restatement of the nullity condition is not the intended answer. -/
def primeMadArithmeticCriterion :
    { test : ℕ → Bool // ∀ p : ℕ, p.Prime → 3 < p →
      (test p = true ↔ 0 < nullitySquare (p - 1)) } := by
  sorry

/-- Prime infinitude (`conj:prime-mad`): infinitely many primes have positive nullity
at side length `p - 1`. See
`LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_fermat_or_mersenne` and
`LightsOutNumberTheory.infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff`
for conditional results. -/
theorem infinitelyManyPrimeMadNumbers :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  sorry

/-! ### Maximum nullity -/

/-- The `4/5` bound (`conj:four-fifths`) and its exact equality cases. -/
theorem nullityFourFifthsBound (n : ℕ) (hn : 1 ≤ n) :
    5 * nullitySquare n ≤ 4 * (n + 1) ∧
      (5 * nullitySquare n = 4 * (n + 1) ↔ ∃ k : ℕ, n = 5 * 2 ^ k - 1) := by
  sorry

/-- Record holders (`conj:records`): the third family starts at exponent one. -/
theorem nullityRecordHolders :
    {n : ℕ | 0 < n ∧ 0 < nullitySquare n ∧
      ∀ m < n, nullitySquare m < nullitySquare n} =
      Set.range (fun k : ℕ => 5 * 2 ^ k - 1) ∪
        Set.range (fun k : ℕ => 31 * 2 ^ k - 1) ∪
          Set.range (fun k : ℕ => 33 * 2 ^ (k + 1) - 1) := by
  sorry

/-! ### Impossible nullities -/

/-- An even value that is never attained as a square-grid nullity. -/
def IsUnattainedEvenNullity (a : ℕ) : Prop :=
  Even a ∧ ∀ n : ℕ, nullitySquare n ≠ a

/-- An unattained even nullity not obtained by iterating `a ↦ 2a + 2`
from a smaller unattained even nullity. -/
def IsImpossibleNullitySeed (a : ℕ) : Prop :=
  IsUnattainedEvenNullity a ∧
    ¬ ∃ b t : ℕ, b < a ∧ 0 < t ∧ IsUnattainedEvenNullity b ∧ a = 2 ^ t * (b + 2) - 2

/-- The infinitely many seeds conjecture (`conj:seeds`). -/
theorem infinitelyManyImpossibleNullitySeeds :
    {a : ℕ | IsImpossibleNullitySeed a}.Infinite := by
  sorry

/-! ### The Most Clicks Problem beyond nullity two -/

/-- The Most Clicks Problem value on the square grid of side length `n`. -/
noncomputable def squareMCP (n : ℕ) : ℕ := by
  classical
  exact MCP (gridGraph n n)

/-- An MCP fit with polynomial formula `f` for odd multipliers `q` at a fixed nullity. -/
def MCPFit (nullity base : ℕ) (f : ℤ → ℤ) : Prop :=
  ∀ q : ℕ, Odd q → nullitySquare (base * q - 1) = nullity →
    (squareMCP (base * q - 1) : ℤ) = f q

/-- The five empirical fits (`conj:mcp-fits`), using the multiplier `q = (n + 1) / base`. -/
theorem empiricalMCPFits :
    MCPFit 4 5 (fun q => 17 * q ^ 2 - 10 * q) ∧
      MCPFit 6 12 (fun q => 88 * q ^ 2 - 24 * q + 1) ∧
      MCPFit 8 10 (fun q => 60 * q ^ 2 - 20 * q - 3) ∧
      MCPFit 8 17 (fun q => 161 * q ^ 2 - 34 * q - 3) ∧
      MCPFit 10 30 (fun q => 506 * q ^ 2 - 60 * q - 3) := by
  sorry

/-- A concrete target for the higher-nullity MCP problem (`prob:higher-mcp`):
give a quasipolynomial formula on some infinite fixed-nullity family of side
lengths `base * q - 1`. Period one gives a polynomial formula. -/
theorem higherNullityMCP :
    ∃ (nullity base period : ℕ) (f : ℕ → Polynomial ℚ),
      4 ≤ nullity ∧ 0 < base ∧ 0 < period ∧
        {q : ℕ | 0 < q ∧ nullitySquare (base * q - 1) = nullity}.Infinite ∧
        ∀ q : ℕ, 0 < q → nullitySquare (base * q - 1) = nullity →
          (squareMCP (base * q - 1) : ℚ) = (f (q % period)).eval (q : ℚ) := by
  sorry

end LightsOut.Conjectures
