import Mathlib.Dynamics.PeriodicPts.Lemmas
import Mathlib.RingTheory.AdjoinRoot
import LightsOut.GridFibonacciPolynomial

/-! Existence of a positive Fibonacci rank from Hunziker, Machiavelo, and Park,
"Chebyshev polynomials over finite fields and reversibility of σ-automata
on square grids", *Theoretical Computer Science* 320 (2004), Corollary 2.8. -/

namespace GridFibonacci

open Polynomial

/-- Every nonzero polynomial divides a Fibonacci polynomial at a positive index. -/
theorem exists_pos_fib_dvd (P : (ZMod 2)[X]) (hP : P ≠ 0) :
    ∃ n : ℕ, 0 < n ∧ P ∣ fib n := by
  have : Finite (AdjoinRoot P) :=
    Finite.of_equiv _ (AdjoinRoot.powerBasis hP).basis.equivFun.toEquiv.symm
  let step : AdjoinRoot P × AdjoinRoot P → AdjoinRoot P × AdjoinRoot P :=
    fun s => (s.2, AdjoinRoot.root P * s.2 + s.1)
  have hinj : Function.Injective step := by
    intro a b h
    obtain ⟨h₂, h₁⟩ := Prod.ext_iff.mp h
    change a.2 = b.2 at h₂
    change AdjoinRoot.root P * a.2 + a.1 = AdjoinRoot.root P * b.2 + b.1 at h₁
    rw [h₂] at h₁
    exact Prod.ext (add_left_cancel h₁) h₂
  -- In the finite quotient, the reversible recurrence returns to (0, 1).
  obtain ⟨n, hn, hperiod⟩ := Function.mem_periodicPts.mp (hinj.mem_periodicPts (0, 1))
  have horbit (k : ℕ) :
      step^[k] (0, 1) = (AdjoinRoot.mk P (fib k), AdjoinRoot.mk P (fib (k + 1))) := by
    induction k with
    | zero => simp
    | succ k ih =>
        rw [Function.iterate_succ_apply', ih, fib_add_two k]
        simp [step, AdjoinRoot.mk_X]
  change step^[n] (0, 1) = (0, 1) at hperiod
  rw [horbit] at hperiod
  exact ⟨n, hn, AdjoinRoot.mk_eq_zero.mp (congrArg Prod.fst hperiod)⟩

end GridFibonacci
