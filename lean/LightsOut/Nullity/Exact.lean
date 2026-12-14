import LightsOut.Fibonacci.FiniteGCD
import LightsOut.Nullity.Recurrence
import LightsOut.Fibonacci.SmallValues
import LightsOut.NumberTheory.PrimePowerEndpoint

/-! Exact nullities at specific square-grid sizes, from finite Fibonacci gcds,
the nullity recurrence, and the prime-power exclusions. -/

/-- The empty square grid has nullity zero. -/
theorem nullitySquare_zero : nullitySquare 0 = 0 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree, GridFibonacci.gcdDegree_zero_left]

namespace GridFibonacci

open Polynomial

/-- The two-by-two nullity follows from the polynomial gcd formula. -/
theorem nullitySquare_two_via_fibonacci : nullitySquare 2 = 0 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_three, natDegree_one]

theorem nullitySquare_four_via_fibonacci : nullitySquare 4 = 4 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_five]
  exact (fib_succ_isMonicOfDegree 4).natDegree_eq

/-- The five-by-five nullity follows from the polynomial gcd formula. -/
theorem nullitySquare_five_via_fibonacci : nullitySquare 5 = 2 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_six]
  compute_degree
  decide

theorem nullitySquare_fourteen_via_fibonacci : nullitySquare 14 = 4 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_fifteen]
  exact (fib_succ_isMonicOfDegree 4).natDegree_eq

theorem nullitySquare_sixteen_via_fibonacci : nullitySquare 16 = 8 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_seventeen, natDegree_pow,
    bitPolynomial_natDegree_eq 5 0x13 (by decide) (by decide)]

theorem nullitySquare_thirty_via_fibonacci : nullitySquare 30 = 20 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_thirtyOne, natDegree_pow,
    bitPolynomial_natDegree_eq 11 0x675 (by decide) (by decide)]

theorem nullitySquare_fifty_via_fibonacci : nullitySquare 50 = 8 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_fiftyOne, natDegree_pow,
    bitPolynomial_natDegree_eq 5 0x13 (by decide) (by decide)]

theorem nullitySquare_sixtyTwo_via_fibonacci : nullitySquare 62 = 24 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_sixtyThree, natDegree_pow,
    bitPolynomial_natDegree_eq 13 0x125b (by decide) (by decide)]

theorem nullitySquare_eightyFour_via_fibonacci : nullitySquare 84 = 12 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  rw [gcd_fib_eightyFive, natDegree_pow,
    bitPolynomial_natDegree_eq 7 0x79 (by decide) (by decide)]

end GridFibonacci

/-- The five-by-five nullity, from the Fibonacci-polynomial proof. -/
theorem nullitySquare_five : nullitySquare 5 = 2 :=
  GridFibonacci.nullitySquare_five_via_fibonacci

/-! ### Values from the nullity recurrence -/

theorem nullitySquare_eleven : nullitySquare 11 = 6 := by
  simpa [nullitySquare_five] using nullitySquare_odd_recurrence 5

theorem nullitySquare_nineteen : nullitySquare 19 = 16 := by
  simpa [GridFibonacci.nullitySquare_four_via_fibonacci] using
    nullitySquare_two_adic 5 2 (by decide : Odd 5)

theorem nullitySquare_twentyThree : nullitySquare 23 = 14 := by
  simpa [GridFibonacci.nullitySquare_two_via_fibonacci] using
    nullitySquare_two_adic 3 3 (by decide : Odd 3)

theorem nullitySquare_twentyNine : nullitySquare 29 = 10 := by
  simpa [GridFibonacci.nullitySquare_fourteen_via_fibonacci] using
    nullitySquare_two_adic 15 1 (by decide : Odd 15)

theorem nullitySquare_fiftyNine : nullitySquare 59 = 22 := by
  simpa [GridFibonacci.nullitySquare_fourteen_via_fibonacci] using
    nullitySquare_two_adic 15 2 (by decide : Odd 15)

theorem nullitySquare_oneHundredOne : nullitySquare 101 = 18 := by
  simpa [GridFibonacci.nullitySquare_fifty_via_fibonacci] using
    nullitySquare_odd_recurrence 50

namespace LightsOutNumberTheory

/-! ### Values at the known Wieferich primes -/

/-- The first positive level of the two-factor exclusion for `1093`. -/
theorem nullitySquare_1093_sub_one : nullitySquare (1093 - 1) = 0 := by
  simpa only [pow_one] using nullitySquare_1093_pow_sub_one 1 le_rfl

/-- The first positive level of the cubic exclusion for `3511`. -/
theorem nullitySquare_3511_sub_one : nullitySquare (3511 - 1) = 0 := by
  simpa only [pow_one] using nullitySquare_3511_pow_sub_one 1 le_rfl

/-- The zero-nullity endpoint for the Wieferich prime `1093`. -/
theorem nullitySquare_1093_sq_sub_one : nullitySquare (1093 ^ 2 - 1) = 0 :=
  nullitySquare_1093_pow_sub_one 2 (by decide)

/-- The zero-nullity endpoint for the Wieferich prime `3511`. -/
theorem nullitySquare_3511_sq_sub_one : nullitySquare (3511 ^ 2 - 1) = 0 :=
  nullitySquare_3511_pow_sub_one 2 (by decide)

end LightsOutNumberTheory
