import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.Polynomial.Degree.IsMonicOfDegree
import Mathlib.Algebra.Squarefree.Basic
import Mathlib.RingTheory.Polynomial.Chebyshev
import Mathlib.RingTheory.Polynomial.Content
import LightsOut.Axioms

/-! Fibonacci-polynomial prediction of Lights Out grid nullity.

The recurrence, four divisibility tests, and power-of-two factorization
are proved below. The cited external assumptions (`fib_gcd`,
`fib_odd_square_root_squarefree`, and `nullityGrid_eq_fibonacci_gcd_degree`)
are declared in `LightsOut.Axioms`.
-/

namespace GridFibonacci

open Polynomial

/-- Every polynomial over `ZMod 2` is already normalized, including zero. -/
theorem normalize_f2_poly (p : (ZMod 2)[X]) : normalize p = p := by
  by_cases hp : p = 0
  · subst p; simp
  · apply Polynomial.Monic.normalize_eq_self
    have hbit : ∀ x : ZMod 2, x ≠ 0 → x = 1 := by decide
    exact hbit p.leadingCoeff (Polynomial.leadingCoeff_ne_zero.mpr hp)

/-- Coprime polynomials over `ZMod 2` have normalized `gcd` equal to `1`. -/
theorem gcd_eq_one_of_isCoprime {P Q : (ZMod 2)[X]} (h : IsCoprime P Q) :
    gcd P Q = 1 :=
  (normalize_gcd P Q).symm.trans
    (normalize_eq_one.mpr
      (h.isUnit_of_dvd' (gcd_dvd_left P Q) (gcd_dvd_right P Q)))

/-- Composing `X + 1` with itself over `ZMod 2` gives `X`. -/
@[simp] theorem comp_X_add_one_self :
    (X + 1 : (ZMod 2)[X]).comp (X + 1) = X := by
  simp [add_assoc, CharTwo.add_self_eq_zero]

/-- Gcd commutes with squaring over `ZMod 2[X]`, proved directly from
Mathlib's `extract_gcd`, `gcd_pow_left_dvd_pow_gcd`, and `gcd_pow_right_dvd_pow_gcd`. -/
theorem gcd_sq_f2_polynomial (P Q : (ZMod 2)[X]) :
    gcd (P ^ 2) (Q ^ 2) = (gcd P Q) ^ 2 := by
  obtain ⟨P', Q', hP, hQ, hu⟩ := extract_gcd P Q
  have hu2 : IsUnit (gcd (P' ^ 2) (Q' ^ 2)) :=
    isUnit_of_dvd_unit
      (gcd_pow_left_dvd_pow_gcd.trans
        (pow_dvd_pow_of_dvd gcd_pow_right_dvd_pow_gcd 2))
      ((hu.pow 2).pow 2)
  have h1 : gcd (P' ^ 2) (Q' ^ 2) = 1 :=
    (normalize_gcd _ _).symm.trans (normalize_eq_one.mpr hu2)
  calc
    gcd (P ^ 2) (Q ^ 2) =
        gcd ((gcd P Q) ^ 2 * P' ^ 2) ((gcd P Q) ^ 2 * Q' ^ 2) := by
      rw [← mul_pow, ← mul_pow, ← hP, ← hQ]
    _ = (gcd P Q) ^ 2 := by
      rw [gcd_mul_left, normalize_f2_poly, h1, mul_one]

@[simp] theorem fib_zero : fib 0 = 0 := rfl

@[simp] theorem fib_one : fib 1 = 1 := rfl

theorem fib_add_two (n : ℕ) :
    fib (n + 2) = X * fib (n + 1) + fib n := rfl

/-- Over `ZMod 2`, `fib n` coincides with Mathlib's Vieta–Fibonacci
(rescaled second-kind Chebyshev) polynomial `Polynomial.Chebyshev.S (ZMod 2) (n - 1)`. -/
theorem fib_eq_chebyshev_S (n : ℕ) :
    fib n = Polynomial.Chebyshev.S (ZMod 2) ((n : ℤ) - 1) := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih ih1 =>
    rw [fib_add_two, ih1, ih, ← CharTwo.sub_eq_add,
      show ((n + 2 : ℕ) : ℤ) - 1 = ((n : ℤ) - 1) + 2 by push_cast; ring,
      Polynomial.Chebyshev.S_add_two,
      show ((n : ℤ) - 1) + 1 = ((n + 1 : ℕ) : ℤ) - 1 by push_cast; ring]

@[simp] theorem fib_two : fib 2 = X := by simp [fib_add_two]

@[simp] theorem fib_three : fib 3 = X ^ 2 + 1 := by
  simp [fib_add_two]
  ring

/-- Evaluation at zero alternates with the parity of the index. -/
theorem eval_zero_fib (n : ℕ) :
    eval (0 : ZMod 2) (fib n) = if n % 2 = 0 then 0 else 1 := by
  have hstep (m : ℕ) : eval (0 : ZMod 2) (fib (m + 2)) = eval 0 (fib m) := by
    simp [fib_add_two]
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simp
  | more n ih _ =>
      rw [hstep, show (n + 2) % 2 = n % 2 by omega]
      exact ih

/-- Evaluation at one repeats with period three. -/
theorem eval_one_fib (n : ℕ) :
    eval (1 : ZMod 2) (fib n) = if n % 3 = 0 then 0 else 1 := by
  have hstep (m : ℕ) : eval (1 : ZMod 2) (fib (m + 3)) = eval 1 (fib m) := by
    rw [show m + 3 = m + 1 + 2 by omega, fib_add_two, fib_add_two m]
    simp only [eval_add, eval_mul, eval_X, one_mul]
    simp [add_assoc, add_left_comm, CharTwo.add_self_eq_zero]
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases hn : n < 3
    · have hc : n = 0 ∨ n = 1 ∨ n = 2 := by omega
      rcases hc with rfl | rfl | rfl <;> simp [fib_add_two]
    · have hs := ih (n - 3) (by omega : n - 3 < n)
      have hp := hstep (n - 3)
      rw [show n - 3 + 3 = n by omega] at hp
      rw [hp, show n % 3 = (n - 3) % 3 by omega]
      exact hs

/-- Divisibility by `X` occurs exactly at the even indices. -/
theorem X_dvd_fib_iff (n : ℕ) :
    (X : (ZMod 2)[X]) ∣ fib n ↔ 2 ∣ n := by
  rw [Polynomial.X_dvd_iff, Polynomial.coeff_zero_eq_eval_zero,
    eval_zero_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 2 = 0 <;> simp [h]

private theorem X_add_one_dvd_iff {p : (ZMod 2)[X]} :
    (X + 1 : (ZMod 2)[X]) ∣ p ↔ eval 1 p = 0 := by
  have hX : (X + 1 : (ZMod 2)[X]) = X - C (1 : ZMod 2) := by
    have hneg : -(1 : (ZMod 2)[X]) = 1 := by norm_cast
    simp [sub_eq_add_neg, hneg]
  rw [hX, Polynomial.dvd_iff_isRoot, Polynomial.IsRoot.def]

/-- Divisibility by `X + 1` occurs exactly at indices divisible by three. -/
theorem X_add_one_dvd_fib_iff (n : ℕ) :
    (X + 1 : (ZMod 2)[X]) ∣ fib n ↔ 3 ∣ n := by
  rw [X_add_one_dvd_iff, eval_one_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 3 = 0 <;> simp [h]

/-- After replacing `X` by `X + 1`, divisibility by `X + 1` occurs
exactly at the even indices. -/
theorem X_add_one_dvd_fib_shift_iff (n : ℕ) :
    (X + 1 : (ZMod 2)[X]) ∣ (fib n).comp (X + 1) ↔ 2 ∣ n := by
  rw [X_add_one_dvd_iff, eval_comp]
  have he : eval (1 : ZMod 2) (X + 1 : (ZMod 2)[X]) = 0 := by
    simp [CharTwo.add_self_eq_zero]
  rw [he, eval_zero_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 2 = 0 <;> simp [h]

/-- After replacing `X` by `X + 1`, divisibility by `X` occurs
exactly at indices divisible by three. -/
theorem X_dvd_fib_shift_iff (n : ℕ) :
    (X : (ZMod 2)[X]) ∣ (fib n).comp (X + 1) ↔ 3 ∣ n := by
  rw [Polynomial.X_dvd_iff, Polynomial.coeff_zero_eq_eval_zero, eval_comp]
  have he : eval (0 : ZMod 2) (X + 1 : (ZMod 2)[X]) = 1 := by simp
  rw [he, eval_one_fib, Nat.dvd_iff_mod_eq_zero]
  by_cases h : n % 3 = 0 <;> simp [h]

/-- The common divisors of two Fibonacci polynomials are exactly the
divisors of the polynomial at the gcd index. This uses `fib_gcd`. -/
theorem dvd_fib_gcd_iff (p : (ZMod 2)[X]) (m n : ℕ) :
    (p ∣ fib m ∧ p ∣ fib n) ↔ p ∣ fib (Nat.gcd m n) := by
  rw [← fib_gcd, dvd_gcd_iff]

/-- Divisibility of indices implies divisibility of Fibonacci polynomials.
This follows from the cited `fib_gcd` assumption. -/
theorem fib_dvd_of_dvd_index {m n : ℕ} (h : m ∣ n) : fib m ∣ fib n := by
  have he : gcd (fib m) (fib n) = fib m := by
    rw [fib_gcd, (Nat.gcd_eq_left_iff_dvd).mpr h]
  rw [← he]
  exact GCDMonoid.gcd_dvd_right _ _

private theorem fib_double_pair (n : ℕ) :
    fib (2 * n) = X * (fib n) ^ 2 ∧
      fib (2 * n + 1) = (fib (n + 1)) ^ 2 + (fib n) ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    obtain ⟨he, ho⟩ := ih
    have hnew : fib (2 * (n + 1)) = X * (fib (n + 1)) ^ 2 := by
      rw [show 2 * (n + 1) = 2 * n + 2 by omega, fib_add_two, he, ho]
      ring_nf
      simp [CharTwo.two_eq_zero]
    constructor
    · exact hnew
    · rw [show 2 * (n + 1) + 1 = (2 * n + 1) + 2 by omega,
        fib_add_two (2 * n + 1),
        show 2 * n + 1 + 1 = 2 * (n + 1) by omega, hnew, ho,
        show n + 1 + 1 = n + 2 by omega, fib_add_two n]
      ring_nf
      simp [CharTwo.two_eq_zero]

/-- The even-index doubling identity in characteristic two. -/
theorem fib_double (n : ℕ) : fib (2 * n) = X * (fib n) ^ 2 :=
  (fib_double_pair n).1

/-- Every odd-indexed Fibonacci polynomial over `ZMod 2` is a square. -/
theorem fib_odd_square (n : ℕ) :
    fib (2 * n + 1) = (fib (n + 1) + fib n) ^ 2 := by
  rw [(fib_double_pair n).2, add_sq]
  simp [CharTwo.two_eq_zero]

/-- Lemma 1.5 of `finite_fields.tex`: every odd-indexed Fibonacci polynomial
is the square of a square-free polynomial. The square-freeness is cited in
`LightsOut.Axioms`. -/
theorem fib_odd_square_squarefree (n : ℕ) :
    ∃ p : (ZMod 2)[X], Squarefree p ∧ fib (2 * n + 1) = p ^ 2 :=
  ⟨_, fib_odd_square_root_squarefree n, fib_odd_square n⟩

/-- The square-free square decomposition at any odd index. -/
theorem fib_square_of_odd (n : ℕ) (hn : Odd n) :
    ∃ p : (ZMod 2)[X], Squarefree p ∧ fib n = p ^ 2 := by
  obtain ⟨k, hk⟩ := hn
  have he : n = 2 * k + 1 := by omega
  rw [he]
  exact fib_odd_square_squarefree k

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

/-- Power-of-two factorization of Fibonacci polynomials over `ZMod 2`.
This holds for any `b`, in particular for odd `b` as in Hunziker,
Machiavelo, and Park, Lemma 2.6. -/
theorem fib_pow_two_mul (b k : ℕ) :
    fib (2 ^ k * b) = X ^ (2 ^ k - 1) * (fib b) ^ (2 ^ k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    have hp : 0 < 2 ^ k := pow_pos (by norm_num) _
    have hindex : 2 ^ (k + 1) * b = 2 * (2 ^ k * b) := by ring
    have hexp : 1 + (2 ^ k - 1) * 2 = 2 ^ (k + 1) - 1 := by
      rw [pow_succ]
      omega
    rw [hindex, fib_double, ih, mul_pow, ← pow_mul, ← pow_mul]
    calc
      X * (X ^ ((2 ^ k - 1) * 2) * fib b ^ (2 ^ k * 2)) =
          X ^ (1 + (2 ^ k - 1) * 2) * fib b ^ (2 ^ k * 2) := by
        rw [pow_add, pow_one]
        ring
      _ = X ^ (2 ^ (k + 1) - 1) * fib b ^ (2 ^ (k + 1)) := by
        rw [hexp, pow_succ]

/-- The polynomial at index `n + 1` is monic of degree `n`. -/
theorem fib_succ_isMonicOfDegree (n : ℕ) :
    (fib (n + 1)).IsMonicOfDegree n := by
  induction n using Nat.twoStepInduction with
  | zero => simp
  | one => simpa using (isMonicOfDegree_X (ZMod 2))
  | more n ih ih1 =>
      have hrec : fib (n + 2 + 1) = X * fib (n + 1 + 1) + fib (n + 1) := by
        simpa [show n + 2 + 1 = n + 1 + 2 by omega] using fib_add_two (n + 1)
      rw [hrec]
      have hm : (fib (n + 1)).natDegree < 1 + (n + 1) := by
        rw [ih.natDegree_eq]
        omega
      simpa only [show 1 + (n + 1) = n + 2 by omega] using
        ((isMonicOfDegree_X (ZMod 2)).mul ih1).add_right hm

theorem fib_succ_ne_zero (n : ℕ) : fib (n + 1) ≠ 0 :=
  (fib_succ_isMonicOfDegree n).ne_zero

/-- A grid with no rows has predicted nullity zero. -/
@[simp] theorem gcdDegree_zero_left (m : ℕ) : gcdDegree 0 m = 0 := by
  simp [gcdDegree]

/-- A grid with no columns has predicted nullity zero. -/
@[simp] theorem gcdDegree_zero_right (n : ℕ) : gcdDegree n 0 = 0 := by
  simp [gcdDegree]

/-- The polynomial prediction cannot decrease if both grid dimensions plus
one divide the corresponding larger dimensions plus one. This uses `fib_gcd`. -/
theorem gcdDegree_mono_of_dvd {n m N M : ℕ}
    (hn : n + 1 ∣ N + 1) (hm : m + 1 ∣ M + 1) :
    gcdDegree n m ≤ gcdDegree N M := by
  unfold gcdDegree
  apply Polynomial.natDegree_le_of_dvd
  · exact gcd_dvd_gcd (fib_dvd_of_dvd_index hn)
      (_root_.map_dvd (compRingHom (X + 1)) (fib_dvd_of_dvd_index hm))
  · intro hg
    exact fib_succ_ne_zero N ((gcd_eq_zero_iff _ _).mp hg).1

/-- Tiling rows and columns independently cannot decrease the polynomial
gcd-degree prediction. -/
theorem gcdDegree_le_tiled (n m k l : ℕ) (hk : 0 < k) (hl : 0 < l) :
    gcdDegree n m ≤ gcdDegree (tiledSize n k) (tiledSize m l) := by
  have hsize (a b : ℕ) (hb : 0 < b) :
      tiledSize a b + 1 = (a + 1) * b := by
    unfold tiledSize
    rw [add_mul]
    omega
  apply gcdDegree_mono_of_dvd
  · rw [hsize n k hk]
    exact ⟨k, by ring⟩
  · rw [hsize m l hl]
    exact ⟨l, by ring⟩

end GridFibonacci

/-- Square-grid specialization of Sutner's formula; depends on the external
assumption `nullityGrid_eq_fibonacci_gcd_degree` in `LightsOut.Axioms`. -/
theorem nullitySquare_eq_fibonacci_gcd_degree (n : ℕ) :
    nullitySquare n = GridFibonacci.gcdDegree n n :=
  nullityGrid_eq_fibonacci_gcd_degree n n

/-- Polynomial proof of the rectangular grid-tiling nullity bound. Unlike the
independent geometric theorem `nullityGrid_le_tiled`, this proof depends on
the external assumptions `fib_gcd` and `nullityGrid_eq_fibonacci_gcd_degree`. -/
theorem nullityGrid_le_tiled_via_fibonacci (n m k l : ℕ)
    (hk : 0 < k) (hl : 0 < l) :
    nullityGrid n m ≤ nullityGrid (tiledSize n k) (tiledSize m l) := by
  rw [nullityGrid_eq_fibonacci_gcd_degree,
    nullityGrid_eq_fibonacci_gcd_degree]
  exact GridFibonacci.gcdDegree_le_tiled n m k l hk hl

/-- Square-grid specialization of the polynomial tiling argument. -/
theorem nullitySquare_le_tiled_via_fibonacci (n k : ℕ) (hk : 0 < k) :
    nullitySquare n ≤ nullitySquare (tiledSize n k) := by
  change nullityGrid n n ≤ nullityGrid (tiledSize n k) (tiledSize n k)
  exact nullityGrid_le_tiled_via_fibonacci n n k k hk hk

private theorem tiledSize_pred_mul (n k : ℕ) (hn : 0 < n) :
    tiledSize (n - 1) k = n * k - 1 := by
  have h : n - 1 + 1 = n := by omega
  calc
    tiledSize (n - 1) k = ((n - 1) + 1) * k - 1 := by
      simp [tiledSize, add_mul]
    _ = n * k - 1 := by rw [h]

/-- The paper's `nk - 1` inequality, generalized to independently tiled
rectangular dimensions. This polynomial proof depends on the cited axioms. -/
theorem nullityGrid_mul_sub_one_ge_via_fibonacci
    (n m k l : ℕ) (hn : 0 < n) (hm : 0 < m)
    (hk : 0 < k) (hl : 0 < l) :
    nullityGrid (n - 1) (m - 1) ≤ nullityGrid (n * k - 1) (m * l - 1) :=
  (nullityGrid_le_tiled_via_fibonacci (n - 1) (m - 1) k l hk hl).trans_eq
    (congrArg₂ nullityGrid (tiledSize_pred_mul n k hn) (tiledSize_pred_mul m l hm))

/-- Square-grid form `d(nk - 1) ≥ d(n - 1)` from the polynomial argument. -/
theorem nullitySquare_mul_sub_one_ge_via_fibonacci
    (n k : ℕ) (hn : 0 < n) (hk : 0 < k) :
    nullitySquare (n - 1) ≤ nullitySquare (n * k - 1) := by
  change nullityGrid (n - 1) (n - 1) ≤ nullityGrid (n * k - 1) (n * k - 1)
  exact nullityGrid_mul_sub_one_ge_via_fibonacci n n k k hn hn hk hk
