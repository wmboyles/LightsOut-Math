import LightsOut.GridFibonacciPolynomial

/-! Strong divisibility from Hunziker, Machiavelo, and Park,
"Chebyshev polynomials over finite fields and reversibility of σ-automata
on square grids", *Theoretical Computer Science* 320 (2004), Proposition 2.2. -/

namespace GridFibonacci

open Polynomial

private theorem fib_add_succ (m n : ℕ) :
    fib (m + n + 1) = fib (m + 1) * fib (n + 1) + fib m * fib n := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one =>
      rw [show m + 1 + 1 = m + 2 by omega, fib_add_two]
      simp [mul_comm]
  | more n ih ih1 =>
      rw [show m + (n + 2) + 1 = (m + n + 1) + 2 by omega, fib_add_two (m + n + 1),
        show m + n + 1 + 1 = m + (n + 1) + 1 by omega, ih1, ih,
        show n + 2 + 1 = (n + 1) + 2 by omega, fib_add_two (n + 1), fib_add_two n]
      ring

private theorem fib_gcd_add (m n : ℕ) :
    gcd (fib m) (fib (n + m)) = gcd (fib m) (fib n) := by
  cases n with
  | zero => simp [normalize_f2_poly]
  | succ n =>
      rw [Nat.add_comm (n + 1) m, ← Nat.add_assoc, fib_add_succ]
      have hdiv (d : (ZMod 2)[X]) (hd : d ∣ fib m) :
          d ∣ fib (m + 1) * fib (n + 1) + fib m * fib n ↔ d ∣ fib (n + 1) := by
        rw [dvd_add_left (hd.mul_right _),
          ((fib_succ_isCoprime m).symm.of_isCoprime_of_dvd_left hd).dvd_mul_left_iff]
      apply dvd_antisymm_of_normalize_eq (normalize_gcd _ _) (normalize_gcd _ _)
      · exact dvd_gcd (gcd_dvd_left _ _) ((hdiv _ (gcd_dvd_left _ _)).mp (gcd_dvd_right _ _))
      · exact dvd_gcd (gcd_dvd_left _ _) ((hdiv _ (gcd_dvd_left _ _)).mpr (gcd_dvd_right _ _))

private theorem fib_gcd_add_mul (m n k : ℕ) :
    gcd (fib m) (fib (n + k * m)) = gcd (fib m) (fib n) := by
  induction k with
  | zero => simp
  | succ k ih => rw [Nat.succ_mul, ← Nat.add_assoc, fib_gcd_add, ih]

/-- Strong divisibility of Fibonacci polynomials, including index zero. -/
theorem fib_gcd (m n : ℕ) :
    gcd (fib m) (fib n) = fib (Nat.gcd m n) := by
  induction m, n using Nat.gcd.induction with
  | H0 => simp [normalize_f2_poly]
  | H1 m n _ ih =>
      have h := fib_gcd_add_mul m (n % m) (n / m)
      rw [Nat.mod_add_div' n m] at h
      rw [Nat.gcd_rec, h, gcd_comm (fib m), ih]

/-- The common divisors of two Fibonacci polynomials are exactly the
divisors of the polynomial at the gcd index. -/
theorem dvd_fib_gcd_iff (p : (ZMod 2)[X]) (m n : ℕ) :
    (p ∣ fib m ∧ p ∣ fib n) ↔ p ∣ fib (Nat.gcd m n) := by
  rw [← fib_gcd, dvd_gcd_iff]

/-- Divisibility of indices implies divisibility of Fibonacci polynomials. -/
theorem fib_dvd_of_dvd_index {m n : ℕ} (h : m ∣ n) : fib m ∣ fib n := by
  have he : gcd (fib m) (fib n) = fib m := by
    rw [fib_gcd, (Nat.gcd_eq_left_iff_dvd).mpr h]
  rw [← he]
  exact GCDMonoid.gcd_dvd_right _ _

/-- The polynomial prediction cannot decrease if both grid dimensions plus
one divide the corresponding larger dimensions plus one. -/
theorem gcdDegree_mono_of_dvd {n m N M : ℕ}
    (hn : n + 1 ∣ N + 1) (hm : m + 1 ∣ M + 1) :
    gcdDegree n m ≤ gcdDegree N M := by
  unfold gcdDegree
  apply Polynomial.natDegree_le_of_dvd
  · exact gcd_dvd_gcd (fib_dvd_of_dvd_index hn)
      (_root_.map_dvd (compRingHom (X + 1)) (fib_dvd_of_dvd_index hm))
  · intro hg
    exact fib_succ_ne_zero N ((gcd_eq_zero_iff _ _).mp hg).1

end GridFibonacci
