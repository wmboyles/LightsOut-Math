import Mathlib.RingTheory.EuclideanDomain
import LightsOut.GridFibonacciPolynomial

/-! The specialization of Ore's product-gcd identity used for Fibonacci
polynomials over `ZMod 2`. See Ore, *Number Theory and Its History* (1948),
Section 5-4, Problem 2, and the lemma `OreGcd` in `finite_fields.tex`. -/

namespace GridFibonacci

open Polynomial

private theorem gcd_X_X_add_one :
    gcd (X : (ZMod 2)[X]) (X + 1) = 1 :=
  gcd_eq_one_of_isCoprime
    ⟨1, 1, by simp [add_comm, add_left_comm, CharTwo.add_self_eq_zero]⟩

/-- Product-gcd reduction for squared factors multiplied by the coprime linear
polynomials `X` and `X + 1`, using Mathlib's `gcd_mul_dvd_mul_gcd`. -/
theorem gcd_X_mul_squares (P Q : (ZMod 2)[X]) :
    gcd (X * P ^ 2) ((X + 1) * Q ^ 2) =
      (gcd P Q) ^ 2 * gcd X (Q ^ 2 / (gcd P Q) ^ 2) *
        gcd (X + 1) (P ^ 2 / (gcd P Q) ^ 2) := by
  let g := (gcd P Q) ^ 2
  by_cases hg : g = 0
  · obtain ⟨rfl, rfl⟩ := (gcd_eq_zero_iff P Q).mp (sq_eq_zero_iff.mp hg)
    simp
  · let A := P ^ 2 / g
    let B := Q ^ 2 / g
    have hg_eq : gcd (P ^ 2) (Q ^ 2) = g := gcd_sq_f2_polynomial P Q
    have hA : g * A = P ^ 2 :=
      EuclideanDomain.mul_div_cancel' hg (hg_eq ▸ gcd_dvd_left _ _)
    have hB : g * B = Q ^ 2 :=
      EuclideanDomain.mul_div_cancel' hg (hg_eq ▸ gcd_dvd_right _ _)
    have hAB : gcd A B = 1 := by
      change gcd (P ^ 2 / g) (Q ^ 2 / g) = 1
      rw [← hg_eq]
      exact gcd_eq_one_of_isCoprime
        (isCoprime_div_gcd_div_gcd_of_gcd_ne_zero (hg_eq.symm ▸ hg))
    have hcross : gcd (X * A) ((X + 1) * B) = gcd X B * gcd (X + 1) A := by
      apply dvd_antisymm_of_normalize_eq (normalize_f2_poly _) (normalize_f2_poly _)
      · calc
          gcd (X * A) ((X + 1) * B) ∣
              gcd (X * A) (X + 1) * gcd (X * A) B := gcd_mul_dvd_mul_gcd _ _ _
          _ = gcd (X + 1) (X * A) * gcd B (X * A) := by
            rw [gcd_comm _ (X + 1), gcd_comm _ B]
          _ ∣ (gcd (X + 1) X * gcd (X + 1) A) * (gcd B X * gcd B A) :=
            mul_dvd_mul (gcd_mul_dvd_mul_gcd _ _ _) (gcd_mul_dvd_mul_gcd _ _ _)
          _ = gcd X B * gcd (X + 1) A := by
            rw [gcd_comm (X + 1) X, gcd_X_X_add_one, gcd_comm B X,
              gcd_comm B A, hAB, one_mul, mul_one, mul_comm]
      · refine dvd_gcd
          (mul_dvd_mul (gcd_dvd_left X B) (gcd_dvd_right (X + 1) A)) ?_
        rw [mul_comm (gcd X B)]
        exact mul_dvd_mul (gcd_dvd_left (X + 1) A) (gcd_dvd_right X B)
    change gcd (X * P ^ 2) ((X + 1) * Q ^ 2) = g * gcd X B * gcd (X + 1) A
    calc
      gcd (X * P ^ 2) ((X + 1) * Q ^ 2) =
          gcd (g * (X * A)) (g * ((X + 1) * B)) := by
        rw [← mul_left_comm X g A, ← mul_left_comm (X + 1) g B, hA, hB]
      _ = g * gcd X B * gcd (X + 1) A := by
        rw [gcd_mul_left, normalize_f2_poly, hcross, mul_assoc]

end GridFibonacci
