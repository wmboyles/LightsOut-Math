import Mathlib.Algebra.MvPolynomial.Degrees
import Mathlib.Algebra.MvPolynomial.Eval
import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure

/-! External result from `AxiomMath/Stacks`
(`StacksFrontier/RingTheory/Polynomial/PlaneCurvePointAvoiding.lean`, commit
`0fda22615cc667db43a1f335ab21abba659c976e`): over every sufficiently large
finite field `F`, an absolutely irreducible plane curve `f` of bounded degree
has a rational point avoiding any curve `g` not divisible by `f`.

The declaration below has the exact namespace, name, universe parameter, and
type of `MvPolynomial.exists_eval_eq_zero_and_eval_ne_zero_of_irreducible_map_algebraicClosure`
in `AxiomMath/Stacks`. If `Stacks` is added as a dependency, replacing this file
with `import StacksFrontier.RingTheory.Polynomial.PlaneCurvePointAvoiding` is a
drop-in replacement requiring no downstream edits. -/

universe u

namespace MvPolynomial

/-- **Points of an absolutely irreducible plane curve off a second curve**
(`AxiomMath/Stacks`, `StacksFrontier.RingTheory.Polynomial.PlaneCurvePointAvoiding`).
For all `d, e` there is `N` such that over every finite field `F` with more than
`N` elements, every `f, g ∈ F[x, y]` of total degrees at most `d` and `e`, with
`f` irreducible over an algebraic closure of `F` and `f ∤ g`, have a common
point with `f = 0` and `g ≠ 0`. -/
theorem exists_eval_eq_zero_and_eval_ne_zero_of_irreducible_map_algebraicClosure (d e : ℕ) :
    ∃ N : ℕ, ∀ (F : Type u) [Field F] [Fintype F], N < Fintype.card F →
      ∀ f g : MvPolynomial (Fin 2) F, f.totalDegree ≤ d → g.totalDegree ≤ e →
        Irreducible (f.map (algebraMap F (AlgebraicClosure F))) → ¬ f ∣ g →
          ∃ x : Fin 2 → F, MvPolynomial.eval x f = 0 ∧ MvPolynomial.eval x g ≠ 0 := by
  sorry

end MvPolynomial
