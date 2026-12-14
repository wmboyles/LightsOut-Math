import Mathlib.Algebra.CharP.Quotient
import LightsOut.ExternalResults.ButtonMadness
import LightsOut.Nullity.Exact
import LightsOut.NumberTheory.PrimePowerStabilization

/-! Positive-nullity families and conditional infinitude of prime mad numbers. -/

namespace LightsOutNumberTheory

open GridFibonacci Polynomial

private theorem fib_square_root_dvd_frobenius {r n : ℕ} {P : (ZMod 2)[X]}
    (hP : Squarefree P) (hodd : Odd n) (hfib : fib n = P ^ 2)
    (hn : n ∣ 2 ^ r - 1 ∨ n ∣ 2 ^ r + 1) :
    P ∣ X ^ (2 ^ r) - X := by
  let K := AlgebraicClosure (ZMod 2)
  let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
  apply dvd_of_squarefree_of_root_imp hP
  intro a ha
  have ha_fib : eval₂ f a (fib n) = 0 := by
    rw [hfib, eval₂_pow, ha, zero_pow (by decide : (2 : ℕ) ≠ 0)]
  obtain ⟨t, _, ht, rfl⟩ := (eval₂_fib_eq_zero_iff_of_odd hodd a).mp ha_fib
  change eval₂ f (t + t⁻¹) (X ^ (2 ^ r) - X) = 0
  rw [eval₂_sub, eval₂_pow, eval₂_X, add_pow_char_pow, inv_pow]
  rcases hn with hn | hn
  · have hp := orderOf_dvd_iff_pow_eq_one.mp ((orderOf_dvd_of_pow_eq_one ht).trans hn)
    have he : 2 ^ r - 1 + 1 = 2 ^ r := Nat.sub_add_cancel (Nat.one_le_two_pow)
    rw [← he, pow_succ, hp, one_mul, sub_self]
  · have hp := orderOf_dvd_iff_pow_eq_one.mp ((orderOf_dvd_of_pow_eq_one ht).trans hn)
    rw [pow_succ] at hp
    rw [eq_inv_of_mul_eq_one_left hp, inv_inv, add_comm t⁻¹ t, sub_self]

private theorem shift_dvd_frobenius {r : ℕ} {P : (ZMod 2)[X]}
    (hP : P ∣ X ^ (2 ^ r) - X) : P.comp (X + 1) ∣ X ^ (2 ^ r) - X := by
  have he : (X ^ (2 ^ r) - X : (ZMod 2)[X]).comp (X + 1) = X ^ (2 ^ r) - X := by
    rw [sub_comp, pow_comp, X_comp, add_pow_char_pow, one_pow, add_sub_add_right_eq_sub]
  conv_rhs => rw [← he]
  exact map_dvd (compRingHom (X + 1)) hP

private theorem gcd_eq_one_of_natDegree_zero {P Q : (ZMod 2)[X]}
    (hP : P ≠ 0) (hd : (gcd P Q).natDegree = 0) : gcd P Q = 1 := by
  have hg : gcd P Q ≠ 0 := fun h => hP ((gcd_eq_zero_iff _ _).mp h).1
  exact eq_one_of_monic_natDegree_zero
    ((normalize_eq_self_iff_monic hg).mp (normalize_f2_poly _)) hd

private theorem isCoprime_of_nullity_zero {n : ℕ} {P : (ZMod 2)[X]}
    (hn : 0 < n) (hP : P ≠ 0) (hfib : fib n = P ^ 2)
    (h : nullitySquare (n - 1) = 0) : IsCoprime P (P.comp (X + 1)) := by
  rw [nullitySquare_eq_fibonacci_gcd_degree, gcdDegree, Nat.sub_add_cancel hn, hfib,
    pow_comp, gcd_sq_f2_polynomial, natDegree_pow] at h
  have hg : (gcd P (P.comp (X + 1))).natDegree = 0 := by omega
  have hg1 := gcd_eq_one_of_natDegree_zero hP hg
  exact isRelPrime_iff_isCoprime.mp (gcd_isUnit_iff_isRelPrime.mp (hg1.symm ▸ isUnit_one))

/-- Every `2^r + 1` with positive even `r` is a mad number: the square grid of
side `2^r` has positive nullity. The square-free part of its Fibonacci
polynomial and its translate both divide `X^(2^r) - X`. If they were coprime,
their product would equal that polynomial, but it does not vanish at zero. -/
theorem nullitySquare_two_pow_pos_of_even {r : ℕ} (hr : 0 < r) (heven : Even r) :
    0 < nullitySquare (2 ^ r) := by
  let q : ℕ := 2 ^ r
  have hq : 1 < q := Nat.one_lt_pow hr.ne' (by decide)
  have hodd : Odd (q + 1) := (even_two.pow_of_ne_zero hr.ne').add_one
  have hmod : (q + 1) % 3 ≠ 0 := by
    simp only [ne_eq, ← Nat.dvd_iff_mod_eq_zero, ← ZMod.natCast_eq_zero_iff]
    change ((2 ^ r + 1 : ℕ) : ZMod 3) ≠ 0
    push_cast
    rw [show (2 : ZMod 3) = -1 by decide, heven.neg_one_pow]
    decide
  obtain ⟨P, hP, hfib⟩ := fib_square_of_odd _ hodd
  let S : (ZMod 2)[X] := X + 1
  let H : (ZMod 2)[X] := X ^ q - X
  have hdiv : P ∣ H := fib_square_root_dvd_frobenius hP hodd hfib (Or.inr (dvd_refl _))
  have hshift : P.comp S ∣ H := shift_dvd_frobenius hdiv
  by_contra! h
  have hcop : IsCoprime P (P.comp S) := isCoprime_of_nullity_zero (n := q + 1)
    hodd.pos hP.ne_zero hfib (by simpa using Nat.eq_zero_of_le_zero h)
  have hmonic : P.Monic :=
    (normalize_eq_self_iff_monic hP.ne_zero).mp (normalize_f2_poly P)
  have hmonicS : (P.comp S).Monic := by
    simpa [S] using hmonic.comp_X_add_C (1 : ZMod 2)
  have hpdeg : 2 * P.natDegree = q := by
    rw [← natDegree_pow, ← hfib, (fib_succ_isMonicOfDegree q).natDegree_eq]
  have hproddeg : (P * P.comp S).natDegree = q := by
    rw [hmonic.natDegree_mul hmonicS, natDegree_comp]
    have hsdeg : S.natDegree = 1 := by simp [S]
    rw [hsdeg, mul_one, ← two_mul, hpdeg]
  have hHmonic : H.Monic := monic_X_pow_sub (by simpa using hq)
  have hHdeg : H.natDegree ≤ q := by
    change (X ^ q - X : (ZMod 2)[X]).natDegree ≤ q
    rw [natDegree_sub_eq_left_of_natDegree_lt (by simpa using hq)]
    simp
  have heq : H = P * P.comp S :=
    eq_of_monic_of_dvd_of_natDegree_le (hmonic.mul hmonicS) hHmonic
      (hcop.mul_dvd hdiv hshift) (hproddeg ▸ hHdeg)
  have hP0 : P.eval 0 ≠ 0 := by
    have h := congrArg (eval 0) hfib
    intro he
    simp [eval_zero_fib, Nat.odd_iff.mp hodd, he] at h
  have hP1 : P.eval 1 ≠ 0 := by
    have h := congrArg (eval 1) hfib
    intro he
    simp [eval_one_fib, hmod, he] at h
  have hz : (P.eval 0) * (P.eval 1) = 0 := by
    simpa [H, S, eval_comp, zero_pow (by omega : q ≠ 0)] using congrArg (eval 0) heq.symm
  exact (mul_ne_zero hP0 hP1) hz

/-- Every Fermat number after `3` gives a positive-nullity grid. -/
theorem nullitySquare_fermat_pos {k : ℕ} (hk : 0 < k) :
    0 < nullitySquare (2 ^ (2 ^ k)) :=
  nullitySquare_two_pow_pos_of_even (by positivity) (even_two.pow_of_ne_zero hk.ne')

private noncomputable def mersenneRoot (k : ℕ) : (ZMod 2)[X] :=
  fib (2 ^ k) + fib (2 ^ k - 1)

private theorem fib_mersenne_eq_sq (k : ℕ) : fib (2 ^ (k + 1) - 1) = mersenneRoot k ^ 2 := by
  have h : 0 < (2 : ℕ) ^ k := by positivity
  rw [pow_succ', show 2 * 2 ^ k - 1 = 2 * (2 ^ k - 1) + 1 by omega, fib_odd_square,
    Nat.sub_add_cancel h, mersenneRoot]

private theorem mersenneRoot_succ (k : ℕ) :
    mersenneRoot (k + 1) = X ^ (2 ^ (k + 1) - 1) + mersenneRoot k ^ 2 := by
  rw [mersenneRoot, fib_mersenne_eq_sq]
  simpa using fib_pow_two_mul 1 (k + 1)

private theorem mersenneRoot_eval_zero (k : ℕ) : eval 0 (mersenneRoot k) = 1 := by
  have h : Odd (2 ^ (k + 1) - 1) := by
    have hp : 0 < (2 : ℕ) ^ k := by positivity
    rw [Nat.odd_iff, pow_succ']
    omega
  have he := congrArg (eval 0) (fib_mersenne_eq_sq k)
  simpa [eval_zero_fib, Nat.odd_iff.mp h, pow_two] using he.symm

private theorem mersenneRoot_eval_one {k : ℕ} (hk : Even k) :
    eval 1 (mersenneRoot k) = 1 := by
  have hr : Odd (k + 1) := hk.add_one
  have hp : 1 ≤ (2 : ℕ) ^ (k + 1) := Nat.one_le_two_pow
  have hmod : (2 ^ (k + 1) - 1) % 3 ≠ 0 := by
    simp only [ne_eq, ← Nat.dvd_iff_mod_eq_zero, ← ZMod.natCast_eq_zero_iff]
    rw [Nat.cast_sub hp]
    push_cast
    rw [show (2 : ZMod 3) = -1 by decide, hr.neg_one_pow]
    decide
  have he := congrArg (eval 1) (fib_mersenne_eq_sq k)
  simpa [eval_one_fib, hmod, pow_two] using he.symm

private theorem mersenne_product_ne (j : ℕ) (hj : 0 < j) (heven : Even j) :
    (X + 1) * (mersenneRoot (j + 2) * (mersenneRoot (j + 2)).comp (X + 1)) ≠
      (X ^ (2 ^ (j + 3) - 1) - 1 : (ZMod 2)[X]) := by
  -- The left side reduces to `1 + X^2` modulo `X^3`, and the right side to `1`.
  let I : Ideal (ZMod 2)[X] := Ideal.span {X ^ 3}
  let f := Ideal.Quotient.mk I
  let x := f X
  have hpow3 : x ^ 3 = 0 := by
    rw [show x ^ 3 = f (X ^ 3) from (map_pow f X 3).symm]
    exact Ideal.Quotient.eq_zero_iff_mem.mpr (Ideal.mem_span_singleton_self _)
  have hn2 : x ^ 2 ≠ 0 := by
    intro h
    have hd : (X : (ZMod 2)[X]) ^ 3 ∣ X ^ 2 :=
      Ideal.mem_span_singleton.mp (Ideal.Quotient.eq_zero_iff_mem.mp ((map_pow f X 2).trans h))
    have hdeg := natDegree_le_of_dvd hd (pow_ne_zero _ X_ne_zero)
    norm_num at hdeg
  have : CharP ((ZMod 2)[X] ⧸ I) 2 := CharP.quotient' 2 I (fun n hn => by
    have hc := X_pow_dvd_iff.mp (Ideal.mem_span_singleton.mp hn) 0 (by decide)
    have hz : (n : ZMod 2) = 0 := by simpa [← coeff_zero_eq_eval_zero] using hc
    simp [← C_eq_natCast, hz])
  have hxzero (d : ℕ) (hd : 3 ≤ d) : x ^ d = 0 := by
    rw [← Nat.add_sub_of_le hd, pow_add, hpow3, zero_mul]
  have hfour (P : (ZMod 2)[X]) : f P ^ 4 = f (C (P.eval 0)) ^ 4 := by
    have hd : X ∣ P - C (P.eval 0) := by simpa using X_sub_C_dvd_sub_C_eval (p := P) (a := 0)
    obtain ⟨Q, hQ⟩ := hd
    have he : f P = x * f Q + f (C (P.eval 0)) := by
      have hh := congrArg f (eq_add_of_sub_eq hQ)
      simpa only [map_add, map_mul, x] using hh
    rw [he, show (4 : ℕ) = 2 ^ 2 by decide, add_pow_char_pow, mul_pow]
    simp [hxzero 4 (by decide)]
  have hlow : 2 ≤ (2 : ℕ) ^ j := by
    simpa using Nat.pow_le_pow_right (n := 2) (by decide) (show 1 ≤ j from hj)
  have hpow : 2 ^ (j + 2) = 4 * (2 : ℕ) ^ j := by rw [pow_add]; ring
  have hpow' : 2 ^ (j + 1) = 2 * (2 : ℕ) ^ j := by rw [pow_succ']
  have hexp1 : 2 ^ (j + 2) - 1 = 4 * (2 ^ j - 1) + 3 := by omega
  have hexp2 : (2 ^ (j + 1) - 1) * 2 = 4 * (2 ^ j - 1) + 2 := by omega
  have hs : (x + 1) ^ 4 = 1 := by
    rw [show (4 : ℕ) = 2 ^ 2 by decide, add_pow_char_pow, one_pow]
    simp [hxzero 4 (by decide)]
  have hP : mersenneRoot (j + 2) =
      X ^ (2 ^ (j + 2) - 1) + X ^ ((2 ^ (j + 1) - 1) * 2) + mersenneRoot j ^ 4 := by
    rw [show j + 2 = j + 1 + 1 by omega, mersenneRoot_succ, mersenneRoot_succ j,
      CharTwo.add_sq, ← pow_mul, ← pow_mul, ← add_assoc]
  have hP0 : f (mersenneRoot (j + 2)) = 1 := by
    rw [hP, map_add, map_add, map_pow, map_pow, map_pow, hexp1, hexp2]
    change x ^ (4 * (2 ^ j - 1) + 3) + x ^ (4 * (2 ^ j - 1) + 2) +
      f (mersenneRoot j) ^ 4 = 1
    rw [hxzero _ (by omega), hxzero _ (by omega), hfour, mersenneRoot_eval_zero]
    simp
  have hP1 : f ((mersenneRoot (j + 2)).comp (X + 1)) = x + 1 := by
    simp only [hP, add_comp, pow_comp, X_comp, map_add, map_pow, hexp1, hexp2, map_one]
    change (x + 1) ^ (4 * (2 ^ j - 1) + 3) + (x + 1) ^ (4 * (2 ^ j - 1) + 2) +
      f ((mersenneRoot j).comp (X + 1)) ^ 4 = x + 1
    simp only [hfour, eval_comp, eval_add, eval_X, eval_one, zero_add, mersenneRoot_eval_one heven,
      map_one, one_pow, pow_add, pow_mul, hs, one_mul]
    calc
      _ = x ^ 3 + (1 + x) := by
        linear_combination (2 * x ^ 2 + 2 * x + 1) *
          (CharTwo.two_eq_zero : (2 : (ZMod 2)[X] ⧸ I) = 0)
      _ = x + 1 := by rw [hpow3, zero_add, add_comm]
  intro he
  have hh := congrArg f he
  have hq : 3 ≤ (2 : ℕ) ^ (j + 3) - 1 := by
    have := Nat.pow_le_pow_right (n := 2) (by decide) (by omega : 3 ≤ j + 3)
    omega
  have hcontr : (x + 1) ^ 2 = 1 := by
    simp only [map_mul, map_add, map_one, map_sub, map_pow, hP0, hP1, one_mul] at hh
    change (x + 1) * (x + 1) = x ^ (2 ^ (j + 3) - 1) - 1 at hh
    simpa only [hxzero _ hq, zero_sub, CharTwo.neg_eq, pow_two] using hh
  exact hn2 (by simpa [CharTwo.add_sq] using hcontr)

private theorem nullitySquare_mersenne_pos_of_odd {r : ℕ} (hr : 5 ≤ r) (ho : Odd r) :
    0 < nullitySquare (2 ^ r - 2) := by
  let j := r - 3
  have hj : 0 < j := by omega
  have hje : Even j := by rw [Nat.even_iff]; have := Nat.odd_iff.mp ho; omega
  have hjr : j + 3 = r := by omega
  let q : ℕ := 2 ^ r
  let P := mersenneRoot (j + 2)
  let S : (ZMod 2)[X] := X + 1
  let H : (ZMod 2)[X] := X ^ q - X
  have hq : 3 ≤ q := (by decide : 3 ≤ 2 ^ 2).trans
    (Nat.pow_le_pow_right (by decide) (by omega))
  have hodd : Odd (q - 1) := by
    have he := (even_two : Even (2 : ℕ)).pow_of_ne_zero (show r ≠ 0 by omega)
    rw [Nat.even_iff] at he
    rw [Nat.odd_iff]
    omega
  have hfib : fib (q - 1) = P ^ 2 := by
    simpa [P, q, show j + 2 + 1 = r by omega] using fib_mersenne_eq_sq (j + 2)
  have hP : Squarefree P := by
    simpa [P, mersenneRoot, Nat.sub_add_cancel Nat.one_le_two_pow] using
      fib_odd_square_root_squarefree (2 ^ (j + 2) - 1)
  have hdvd : P ∣ H := fib_square_root_dvd_frobenius hP hodd hfib (Or.inl (dvd_refl _))
  by_contra! h
  have hcop : IsCoprime P (P.comp S) := isCoprime_of_nullity_zero hodd.pos hP.ne_zero hfib
    (by simpa [Nat.sub_sub] using Nat.eq_zero_of_le_zero h)
  obtain ⟨B, hB⟩ := hcop.mul_dvd hdvd (shift_dvd_frobenius hdvd)
  have hP0 : P.eval 0 = 1 := mersenneRoot_eval_zero _
  have hP1 : P.eval 1 = 1 := mersenneRoot_eval_one (hje.add (by decide : Even 2))
  have hB0 : B.eval 0 = 0 := by
    simpa [H, eval_comp, hP0, hP1, S, zero_pow (by omega : q ≠ 0)] using congrArg (eval 0) hB.symm
  have hB1 : B.eval 1 = 0 := by
    simpa [H, eval_comp, S, hP0, hP1, CharTwo.add_self_eq_zero] using congrArg (eval 1) hB.symm
  have hXB : X ∣ B := X_dvd_iff.mpr (by rwa [coeff_zero_eq_eval_zero])
  have hSB : S ∣ B := by
    simpa [S, CharTwo.sub_eq_add] using dvd_iff_isRoot.mpr hB1
  have hXS : IsCoprime (X : (ZMod 2)[X]) S :=
    ⟨1, 1, by simp [S, ← add_assoc X X 1, CharTwo.add_self_eq_zero]⟩
  have hXSB : X * S ∣ B := hXS.mul_dvd hXB hSB
  have hPdeg : 2 * P.natDegree = q - 2 := by
    have he : q - 2 + 1 = q - 1 := by omega
    rw [← natDegree_pow, ← hfib, ← he, (fib_succ_isMonicOfDegree _).natDegree_eq]
  have hPmonic := (normalize_eq_self_iff_monic hP.ne_zero).mp (normalize_f2_poly P)
  have hSmonic : S.Monic := by simpa [S] using monic_X_add_C (1 : ZMod 2)
  have hPshiftMonic : (P.comp S).Monic := by simpa [S] using hPmonic.comp_X_add_C (1 : ZMod 2)
  have hPSmonic := hPmonic.mul hPshiftMonic
  have hPSdeg : (P * P.comp S).natDegree = q - 2 := by
    have hsdeg : S.natDegree = 1 := by simp [S]
    rw [hPmonic.natDegree_mul hPshiftMonic, natDegree_comp, hsdeg, mul_one, ← two_mul, hPdeg]
  have hHmonic : H.Monic := monic_X_pow_sub (by simpa using (by omega : 1 < q))
  have hHdeg : H.natDegree = q := by
    change (X ^ q - X : (ZMod 2)[X]).natDegree = q
    rw [natDegree_sub_eq_left_of_natDegree_lt (by simpa using (by omega : 1 < q))]
    simp
  have hBmonic : B.Monic := hPSmonic.of_mul_monic_left (hB ▸ hHmonic)
  have hBdeg : B.natDegree = 2 := by
    have h := congrArg natDegree hB
    rw [hHdeg, hPSmonic.natDegree_mul hBmonic, hPSdeg] at h
    omega
  have hB_eq : B = X * S := eq_of_monic_of_dvd_of_natDegree_le (monic_X.mul hSmonic) hBmonic
    hXSB (by rw [hBdeg, monic_X.natDegree_mul hSmonic]; simp [S])
  have heq : X * (S * (P * P.comp S)) = X * (X ^ (q - 1) - 1) := by
    calc
      _ = H := by rw [hB, hB_eq]; ring
      _ = _ := by
        rw [mul_sub, mul_one, ← pow_succ', Nat.sub_add_cancel (by omega : 1 ≤ q)]
  apply mersenne_product_ne j hj hje
  simpa only [hjr] using mul_left_cancel₀ X_ne_zero heq

private theorem nullitySquare_mersenne_pos_of_exp_dvd {a b : ℕ} (hab : a ∣ b)
    (ha : 0 < a) (hb : 0 < b) (hpos : 0 < nullitySquare (2 ^ a - 2)) :
    0 < nullitySquare (2 ^ b - 2) := by
  have ha' : 0 < 2 ^ a - 1 := Nat.sub_pos_of_lt (Nat.one_lt_pow ha.ne' (by decide))
  have hb' : 0 < 2 ^ b - 1 := Nat.sub_pos_of_lt (Nat.one_lt_pow hb.ne' (by decide))
  obtain ⟨k, hk⟩ := Nat.pow_sub_one_dvd_pow_sub_one 2 hab
  have hkpos : 0 < k := by
    by_contra! h
    simp [Nat.eq_zero_of_le_zero h] at hk
    omega
  have htiling := nullitySquare_mul_sub_one_ge_via_fibonacci (2 ^ a - 1) k ha' hkpos
  rw [← hk, Nat.sub_sub, Nat.sub_sub] at htiling
  exact hpos.trans_le htiling

/-- Every Mersenne number `2^r - 1` with `r ≥ 4` gives a positive-nullity grid.
For an even exponent, tile from a known grid at exponent `4` or `6`, or
from the grid for the odd half-exponent. -/
theorem nullitySquare_mersenne_pos {r : ℕ} (hr : 4 ≤ r) :
    0 < nullitySquare (2 ^ r - 2) := by
  rcases Nat.even_or_odd r with ⟨k, hk⟩ | ho
  · have h2k : r = 2 * k := by omega
    by_cases h4 : 4 ∣ r
    · apply nullitySquare_mersenne_pos_of_exp_dvd h4 (by decide) (by omega)
      simpa using (show 0 < nullitySquare 14 by rw [nullitySquare_fourteen_via_fibonacci]; decide)
    · have hodd : Odd k := by
        apply Nat.not_even_iff_odd.mp
        rintro ⟨l, hl⟩
        exact h4 ⟨l, by omega⟩
      by_cases h3 : k = 3
      · have : r = 6 := by omega
        rw [this, show (2 : ℕ) ^ 6 - 2 = 62 by decide, nullitySquare_sixtyTwo_via_fibonacci]
        decide
      · have h5 : 5 ≤ k := by have := Nat.odd_iff.mp hodd; omega
        exact nullitySquare_mersenne_pos_of_exp_dvd ⟨2, by omega⟩ (by omega) (by omega)
          (nullitySquare_mersenne_pos_of_odd h5 hodd)
  · have h5 : 5 ≤ r := by have := Nat.odd_iff.mp ho; omega
    exact nullitySquare_mersenne_pos_of_odd h5 ho

/-- Every Mersenne number greater than `7` gives a positive-nullity grid. -/
theorem nullitySquare_mersenne_sub_one_pos {r : ℕ}
    (hgt : 7 < 2 ^ r - 1) : 0 < nullitySquare ((2 ^ r - 1) - 1) := by
  have hr : 4 ≤ r := by
    by_contra! hh
    have : 2 ^ r ≤ (2 : ℕ) ^ 3 := Nat.pow_le_pow_right (by decide) (by omega)
    omega
  simpa only [Nat.sub_sub] using nullitySquare_mersenne_pos hr

section Wagstaff

local notation "K" => AlgebraicClosure (ZMod 2)

private theorem reciprocalSum_ne_one_of_prime_pow {p : ℕ} (hp : p.Prime) (hp3 : 3 < p)
    {t : K} (ht : t ^ p = 1) : t + t⁻¹ ≠ 1 := by
  have ht0 : t ≠ 0 := by
    rintro rfl
    simp [zero_pow hp.ne_zero] at ht
  intro he
  have ht2 : t ^ 2 + 1 = t := by
    have h := congrArg (t * ·) he
    simpa only [mul_add, mul_inv_cancel₀ ht0, pow_two, mul_one] using h
  have ht3 : t ^ 3 = 1 := by
    have ht2' := CharTwo.add_eq_iff_eq_add.mp ht2
    calc
      t ^ 3 = (t + 1) * t := by rw [pow_succ, ht2']
      _ = t ^ 2 + t := by ring
      _ = 1 := by rw [ht2', add_right_comm, CharTwo.add_self_eq_zero, zero_add]
  have hcop : Nat.Coprime 3 p := Nat.prime_three.coprime_iff_not_dvd.mpr
    (fun h => (ne_of_lt hp3) ((Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp h))
  have ht1 := orderOf_eq_one_iff.mp (Nat.dvd_one.mp
    (hcop.gcd_eq_one ▸ Nat.dvd_gcd (orderOf_dvd_of_pow_eq_one ht3) (orderOf_dvd_of_pow_eq_one ht)))
  simp [ht1, CharTwo.add_self_eq_zero] at he

private theorem nullitySquare_pos_of_root_pair {n : ℕ} (hodd : Odd n) {t s : K}
    (ht : t ^ n = 1) (hs : s ^ n = 1) (ht1 : t ≠ 1) (hs1 : s ≠ 1)
    (hxy : (t + t⁻¹) + (s + s⁻¹) = 1) : 0 < nullitySquare (n - 1) := by
  let a := t + t⁻¹
  let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
  have ha : eval₂ f a (fib n) = 0 :=
    (eval₂_fib_eq_zero_iff_of_odd hodd a).mpr ⟨t, ht1, ht, rfl⟩
  have hb : eval₂ f (a + 1) (fib n) = 0 := by
    have hrel : (s + s⁻¹) + a = 1 := by rw [add_comm]; exact hxy
    refine (eval₂_fib_eq_zero_iff_of_odd hodd (a + 1)).mpr ⟨s, hs1, hs, ?_⟩
    simpa only [add_comm] using (CharTwo.add_eq_iff_eq_add.mp hrel).symm
  have hb' : eval₂ f a ((fib n).comp (X + 1)) = 0 := by
    simpa only [eval₂_comp, eval₂_add, eval₂_X, eval₂_one] using hb
  rw [nullitySquare_eq_fibonacci_gcd_degree, gcdDegree, Nat.sub_add_cancel hodd.pos]
  by_contra! h
  have hp0 : fib n ≠ 0 := by
    simpa only [Nat.sub_add_cancel hodd.pos] using fib_succ_ne_zero (n - 1)
  have hg := gcd_eq_one_of_natDegree_zero hp0 (Nat.eq_zero_of_le_zero h)
  simpa [hg] using LightsOutNumberTheory.eval₂_gcd_eq_zero f a ha hb'

/-- The finite-field point-existence result implies positive square-grid
nullity at a Wagstaff prime. The point count itself is not used as an axiom. -/
theorem nullitySquare_wagstaff_pos_of_curve_point {p r : ℕ} (hp : p.Prime) (hp3 : 3 < p)
    (hsize : 3 * p = 2 ^ r + 1) (hpoint : WagstaffCurveHasPoint r) :
    0 < nullitySquare (p - 1) := by
  obtain ⟨x, y, hx, hy, hxy⟩ := hpoint
  have ht : (x ^ 3) ^ p = 1 := by rwa [← pow_mul, hsize]
  have hs : (y ^ 3) ^ p = 1 := by rwa [← pow_mul, hsize]
  have ht1 : x ^ 3 ≠ 1 := by
    intro he
    exact reciprocalSum_ne_one_of_prime_pow hp hp3 hs
      (by simpa [he, CharTwo.add_self_eq_zero] using hxy)
  have hs1 : y ^ 3 ≠ 1 := by
    intro he
    exact reciprocalSum_ne_one_of_prime_pow hp hp3 ht
      (by simpa [he, CharTwo.add_self_eq_zero] using hxy)
  exact nullitySquare_pos_of_root_pair (hp.odd_of_ne_two (by omega)) ht hs ht1 hs1 hxy

private theorem wagstaff_mul_three {r : ℕ} (ho : Odd r) :
    3 * ((2 ^ r + 1) / 3) = 2 ^ r + 1 := by
  have hd : 3 ∣ 2 ^ r + 1 := by
    rw [← ZMod.natCast_eq_zero_iff]
    push_cast
    rw [show (2 : ZMod 3) = -1 by decide, ho.neg_one_pow, neg_add_cancel]
  rw [mul_comm, Nat.div_mul_cancel hd]

/-- Nonidentity cubes give positive nullity at Wagstaff numbers, including composites. -/
theorem nullitySquare_wagstaff_pos_of_nontrivial_point {r : ℕ} (ho : Odd r)
    (hpoint : WagstaffCurveHasNontrivialPoint r) : 0 < nullitySquare ((2 ^ r + 1) / 3 - 1) := by
  obtain ⟨x, y, hx, hy, hx1, hy1, he⟩ := hpoint
  have hsize := wagstaff_mul_three ho
  have hthree : Odd (3 * ((2 ^ r + 1) / 3)) := by
    rw [hsize]
    exact ((even_two : Even (2 : ℕ)).pow_of_ne_zero ho.pos.ne').add_one
  have hn := (Nat.odd_mul.mp hthree).2
  exact nullitySquare_pos_of_root_pair hn (by rwa [← pow_mul, hsize])
    (by rwa [← pow_mul, hsize]) hx1 hy1 he

/-- The point-count estimate implies positive nullity at every Wagstaff number
of odd exponent at least fifteen, without a primality assumption. -/
theorem nullitySquare_wagstaff_pos_of_affine_bound (hbound : WagstaffAffinePointCountBound)
    {r : ℕ} (hr : 15 ≤ r) (ho : Odd r) : 0 < nullitySquare ((2 ^ r + 1) / 3 - 1) :=
  nullitySquare_wagstaff_pos_of_nontrivial_point ho
    (wagstaffCurveHasNontrivialPoint_of_affine_bound hbound hr ho)

/-- The prime specialization of the point-count implication. -/
theorem nullitySquare_wagstaff_prime_pos (hbound : WagstaffAffinePointCountBound)
    {r : ℕ} (hr : 15 ≤ r) (ho : Odd r) (_hp : ((2 ^ r + 1) / 3).Prime) :
    0 < nullitySquare ((2 ^ r + 1) / 3 - 1) :=
  nullitySquare_wagstaff_pos_of_affine_bound hbound hr ho

end Wagstaff

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1500000 in
-- Kernel reduction checks the packed product coefficient by coefficient.
/-- The Wagstaff prime `683 = (2^11 + 1)/3` gives a positive-nullity grid,
certified by a nonconstant translation-invariant factor of `fib 683`. -/
theorem nullitySquare_sixHundredEightyTwo_pos : 0 < nullitySquare 682 := by
  let g := bitPolynomial 23 0x7912a9
  let a := bitPolynomial 320
    0xba10857d8cba37f726ceade7a51dc32a1b29ca1630f7882ed08215e1bca6039d5f854319a93baa2f
  let b := bitPolynomial 342
    0x37073700000737003707370000000000000000000007370037073700000000003707370000073700370737
  have hb : fib 683 = b ^ 2 := fib_odd_eq_square_of_bitmask 341 _ (by decide)
  have ha : g * a = b := by
    apply bitPolynomial_mul_cert _ _ _ _ _ _ (by decide) (by decide) (by decide) (by decide)
    decide
  have hshift : g.comp (X + 1) = g := bitPolynomial_shift_eq _ _ _ (by decide) (by decide)
  have hdvd : g ∣ fib 683 := by
    rw [hb, ← ha, pow_two]
    exact dvd_mul_of_dvd_left (dvd_mul_right _ _) _
  have hdvd' : g ∣ (fib 683).comp (X + 1) := by
    rw [← hshift]
    exact map_dvd (compRingHom (X + 1)) hdvd
  have hdeg : g.natDegree = 22 := bitPolynomial_natDegree_eq _ _ (by decide) (by decide)
  rw [nullitySquare_eq_fibonacci_gcd_degree, gcdDegree]
  have hn : gcd (fib 683) ((fib 683).comp (X + 1)) ≠ 0 :=
    fun h => fib_succ_ne_zero 682 ((gcd_eq_zero_iff _ _).mp h).1
  exact (by omega : 0 < g.natDegree).trans_le (natDegree_le_of_dvd (dvd_gcd hdvd hdvd') hn)

/-- Odd multiples of exponent eleven give positive nullity by tiling from
the checked Wagstaff example `683`. This subfamily needs no point count. -/
theorem nullitySquare_wagstaff_eleven_mul_pos {k : ℕ} (hk : Odd k) :
    0 < nullitySquare ((2 ^ (11 * k) + 1) / 3 - 1) := by
  have he : Odd (11 * k) := (by decide : Odd 11).mul hk
  have hsize := wagstaff_mul_three he
  have hd : 683 ∣ (2 ^ (11 * k) + 1) / 3 := by
    apply (Nat.mul_dvd_mul_iff_left (by decide : 0 < 3)).mp
    rw [hsize, show 3 * 683 = (2 : ℕ) ^ 11 + 1 by decide, pow_mul]
    simpa only [one_pow] using hk.nat_add_dvd_pow_add_pow (2 ^ 11) 1
  obtain ⟨m, hm⟩ := hd
  have hmpos : 0 < m := by
    by_contra! hh
    rw [Nat.eq_zero_of_le_zero hh, mul_zero] at hm
    rw [hm, mul_zero] at hsize
    exact Nat.succ_ne_zero _ hsize.symm
  rw [hm]
  exact nullitySquare_sixHundredEightyTwo_pos.trans_le
    (nullitySquare_mul_sub_one_ge_via_fibonacci 683 m (by decide) hmpos)

/-- Infinitely many primes among the Fermat and Mersenne numbers imply
infinitely many prime mad numbers. -/
theorem infinitelyManyPrimeMadNumbers_of_fermat_or_mersenne
    (h : {p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ ∃ r : ℕ, p = 2 ^ r - 1)}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  refine (h.sdiff (Set.finite_le_nat 7)).mono ?_
  rintro p ⟨⟨hp, ⟨k, rfl⟩ | ⟨r, rfl⟩⟩, hgt⟩
  · have hk : 0 < k := by
      by_contra! hk
      exact hgt (by simp [Nat.eq_zero_of_le_zero hk])
    exact ⟨hp, by simpa using nullitySquare_fermat_pos hk⟩
  · exact ⟨hp, nullitySquare_mersenne_sub_one_pos (Nat.lt_of_not_ge hgt)⟩

/-- Infinitely many primes in the union of the Fermat, Mersenne and Wagstaff
families suffice, once the eventual Wagstaff curve point-existence bound is
available. The cutoff allows finitely many exceptional exponents. -/
theorem infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff
    (hW : ∃ cutoff : ℕ, ∀ r ≥ cutoff, Odd r → WagstaffCurveHasPoint r)
    (h : {p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ (∃ r : ℕ, p = 2 ^ r - 1) ∨
        ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1)}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  have hunion : ({p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ ∃ r : ℕ, p = 2 ^ r - 1)} ∪
      {p : ℕ | p.Prime ∧ ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1}).Infinite := by
    refine h.mono ?_
    intro p hp
    rcases hp with ⟨hp, hf | hm | hw⟩
    · exact Or.inl ⟨hp, Or.inl hf⟩
    · exact Or.inl ⟨hp, Or.inr hm⟩
    · exact Or.inr ⟨hp, hw⟩
  rcases Set.infinite_union.mp hunion with hFM | hWagstaff
  · exact infinitelyManyPrimeMadNumbers_of_fermat_or_mersenne hFM
  · obtain ⟨cutoff, hcutoff⟩ := hW
    refine (hWagstaff.sdiff (Set.finite_le_nat (2 ^ cutoff + 3))).mono ?_
    rintro p ⟨⟨hp, r, hr, hsize⟩, hgt⟩
    change ¬p ≤ 2 ^ cutoff + 3 at hgt
    have hlarge : cutoff ≤ r := by
      by_contra! hsmall
      have hpow : 2 ^ r ≤ (2 : ℕ) ^ cutoff := Nat.pow_le_pow_right (by decide) hsmall.le
      omega
    have hp3 : 3 < p := (Nat.le_add_left 3 _).trans_lt (Nat.lt_of_not_ge hgt)
    exact ⟨hp, nullitySquare_wagstaff_pos_of_curve_point hp hp3 hsize
      (hcutoff r hlarge hr)⟩

/-- The affine estimate supplies the Wagstaff input to the three-family theorem. -/
theorem infinitelyManyPrimeMadNumbers_of_affine_bound
    (hbound : WagstaffAffinePointCountBound)
    (h : {p : ℕ | p.Prime ∧
      ((∃ k : ℕ, p = 2 ^ (2 ^ k) + 1) ∨ (∃ r : ℕ, p = 2 ^ r - 1) ∨
        ∃ r : ℕ, Odd r ∧ 3 * p = 2 ^ r + 1)}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite :=
  infinitelyManyPrimeMadNumbers_of_fermat_mersenne_or_wagstaff
    ⟨15, fun _ hr ho => wagstaffCurveHasPoint_of_affine_bound hbound hr ho⟩ h

/-- Infinitely many Fermat primes would imply infinitely many prime mad numbers. -/
theorem infinitelyManyPrimeMadNumbers_of_fermat
    (h : {k : ℕ | Nat.Prime (2 ^ (2 ^ k) + 1)}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  have hmono : StrictMono (fun k : ℕ => 2 ^ (2 ^ k) + 1 : ℕ → ℕ) := by
    intro a b hab
    exact Nat.add_lt_add_right
      (Nat.pow_lt_pow_right (by decide) (Nat.pow_lt_pow_right (by decide) hab)) 1
  have h' := h.sdiff (Set.finite_singleton 0)
  refine (h'.image hmono.injective.injOn).mono ?_
  rintro _ ⟨k, ⟨hk, hk0⟩, rfl⟩
  refine ⟨hk, ?_⟩
  simpa using nullitySquare_fermat_pos (Nat.pos_of_ne_zero hk0)

section TorusKummer

/-- Rational points on the smooth torus Kummer locus
`(x^m + x^(-m)) + (y^m + y^(-m)) = 1` inside `μ_M × μ_M ⊆ (𝔽̄₂ˣ)²`. For
`M = 2^r - 1` (split torus) or `M = 2^r + 1` (norm-one torus) and odd `m`, this
is the open locus of a smooth, proper, geometrically irreducible curve over
`𝔽_(2^r)` of genus `2m² - 2m + 1` with `4m` geometric boundary points
(`conditional_bounds.tex`, proof of `thm:barrier`). -/
def TorusKummerPoint (M m : ℕ) :=
  {xy : AlgebraicClosure (ZMod 2) × AlgebraicClosure (ZMod 2) //
    xy.1 ^ M = 1 ∧ xy.2 ^ M = 1 ∧
      (xy.1 ^ m + (xy.1 ^ m)⁻¹) + (xy.2 ^ m + (xy.2 ^ m)⁻¹) = 1}

/-- Smooth Hasse–Weil lower bound on `TorusKummerPoint M m` for `M = 2^r ± 1`
and odd `m`, written in squared `ℕ` form (`A - B = 0` when `A ≤ B`, and
`(A - B)² ≤ (2g)² · 2^r` is equivalent to `A ≤ B + 2g √(2^r)`). Because the
projective completion is smooth of genus `g = 2m² - 2m + 1`, this requires only
the smooth proper Weil bound rather than Aubry–Perret's bound for singular
plane curves. -/
def TorusKummerWeilBound : Prop :=
  ∀ r m : ℕ, 0 < r → Odd m → ∀ M ∈ ({2 ^ r - 1, 2 ^ r + 1} : Set ℕ),
    (2 ^ r + 1 - (Nat.card (TorusKummerPoint M m) + 4 * m)) ^ 2 ≤
      (2 * (2 * m ^ 2 - 2 * m + 1)) ^ 2 * 2 ^ r

private theorem torusKummerPoint_finite {M : ℕ} (hM : 0 < M) (m : ℕ) :
    Finite (TorusKummerPoint M m) := by
  classical
  let K := AlgebraicClosure (ZMod 2)
  let R : K[X] := X ^ M - 1
  have hR : R ≠ 0 := by
    intro h0
    have he := congrArg (eval 0) h0
    simp [R, zero_pow hM.ne'] at he
  let T := R.roots.toFinset
  have hmem {z : K} (hz : z ^ M = 1) : z ∈ T := by
    rw [Multiset.mem_toFinset, mem_roots hR, IsRoot.def]
    simpa [R] using sub_eq_zero.mpr hz
  let f (P : TorusKummerPoint M m) : T × T :=
    (⟨P.val.1, hmem P.property.1⟩, ⟨P.val.2, hmem P.property.2.1⟩)
  apply Finite.of_injective f
  intro P Q he
  exact Subtype.ext (congrArg (fun z : T × T => ((z.1 : K), (z.2 : K))) he)

/-- At `m = 3`, `TorusKummerWeilBound` supplies a nontrivial Wagstaff point for
every odd `r ≥ 11` (improving the `r ≥ 15` threshold of the degree-12 singular
model and avoiding singular-curve point counts). -/
theorem wagstaffCurveHasNontrivialPoint_of_torusKummer_weil
    (hbound : TorusKummerWeilBound) {r : ℕ} (hr : 11 ≤ r) :
    WagstaffCurveHasNontrivialPoint r := by
  classical
  let M := 2 ^ r + 1
  have hM_pos : 0 < M := by positivity
  have := torusKummerPoint_finite hM_pos 3
  have hw := hbound r 3 (by omega) (by decide) M (Set.mem_insert_of_mem _ (Set.mem_singleton M))
  have hpow : 2048 ≤ 2 ^ r := Nat.pow_le_pow_right (n := 2) (by decide) hr
  have hc_gt : 36 < Nat.card (TorusKummerPoint M 3) := by
    by_contra! hle
    have hsub_le : 2 ^ r - 47 ≤ 2 ^ r + 1 - (Nat.card (TorusKummerPoint M 3) + 4 * 3) := by
      omega
    have hsq_le : (2 ^ r - 47) ^ 2 ≤
        (2 ^ r + 1 - (Nat.card (TorusKummerPoint M 3) + 4 * 3)) ^ 2 :=
      Nat.pow_le_pow_left hsub_le 2
    have hadd : (2 ^ r - 47) + 47 = 2 ^ r := Nat.sub_add_cancel (by omega)
    have hg : (2 * (2 * 3 ^ 2 - 2 * 3 + 1)) ^ 2 = 676 := by decide
    rw [hg] at hw
    have hcomb := hsq_le.trans hw
    nlinarith
  by_contra! hdeg
  let K := AlgebraicClosure (ZMod 2)
  let A : K[X] := X ^ 3 - 1
  let B : K[X] := X ^ 6 + X ^ 3 + 1
  have hA0 : A ≠ 0 := by intro h0; have h := congrArg (eval 0) h0; simp [A] at h
  have hB0 : B ≠ 0 := by intro h0; have h := congrArg (eval 0) h0; simp [B] at h
  have hAdeg : A.natDegree ≤ 3 := by dsimp [A]; compute_degree
  have hBdeg : B.natDegree ≤ 6 := by dsimp [B]; compute_degree
  let SA := A.roots.toFinset
  let SB := B.roots.toFinset
  have hSA : SA.card ≤ 3 := (Multiset.toFinset_card_le _).trans (A.card_roots'.trans hAdeg)
  have hSB : SB.card ≤ 6 := (Multiset.toFinset_card_le _).trans (B.card_roots'.trans hBdeg)
  have hmemA {z : K} (hz : z ^ 3 = 1) : z ∈ SA := by
    rw [Multiset.mem_toFinset, mem_roots hA0, IsRoot.def]
    simpa [A] using sub_eq_zero.mpr hz
  have hmemB {z : K} (hzM : z ^ M = 1) (htr : z ^ 3 + (z ^ 3)⁻¹ = 1) : z ∈ SB := by
    have hz0 : z ≠ 0 := by rintro rfl; simp [zero_pow hM_pos.ne'] at hzM
    have hz3_ne : z ^ 3 ≠ 0 := pow_ne_zero 3 hz0
    have hmul : z ^ 6 + 1 = z ^ 3 := by
      calc
        z ^ 6 + 1 = z ^ 3 * (z ^ 3 + (z ^ 3)⁻¹) := by
          rw [mul_add, mul_inv_cancel₀ hz3_ne]; ring
        _ = z ^ 3 := by rw [htr, mul_one]
    have hroot : z ^ 6 + z ^ 3 + 1 = 0 := by
      have h1 := CharTwo.add_eq_zero.mpr hmul
      linear_combination h1
    rw [Multiset.mem_toFinset, mem_roots hB0, IsRoot.def]
    simpa [B] using hroot
  have hall (P : TorusKummerPoint M 3) : P.val.1 ^ 3 = 1 ∨ P.val.2 ^ 3 = 1 := by
    by_contra! hboth
    exact hdeg ⟨P.val.1, P.val.2, P.property.1, P.property.2.1, hboth.1, hboth.2, P.property.2.2⟩
  let inj : TorusKummerPoint M 3 → (SA × SB) ⊕ (SB × SA) := fun P =>
    if hx3 : P.val.1 ^ 3 = 1 then
      have hytr : P.val.2 ^ 3 + (P.val.2 ^ 3)⁻¹ = 1 := by
        have he := P.property.2.2
        simpa [hx3, CharTwo.add_self_eq_zero] using he
      Sum.inl (⟨P.val.1, hmemA hx3⟩, ⟨P.val.2, hmemB P.property.2.1 hytr⟩)
    else
      have hy3 : P.val.2 ^ 3 = 1 := (hall P).resolve_left hx3
      have hxtr : P.val.1 ^ 3 + (P.val.1 ^ 3)⁻¹ = 1 := by
        have he := P.property.2.2
        simpa [hy3, CharTwo.add_self_eq_zero] using he
      Sum.inr (⟨P.val.1, hmemB P.property.1 hxtr⟩, ⟨P.val.2, hmemA hy3⟩)
  have hinj : Function.Injective inj := by
    intro P Q he
    let proj : (SA × SB) ⊕ (SB × SA) → K × K :=
      Sum.elim (fun ab => (ab.1.val, ab.2.val)) (fun ba => (ba.1.val, ba.2.val))
    have hproj (R : TorusKummerPoint M 3) : proj (inj R) = R.val := by
      dsimp only [inj]
      split_ifs <;> rfl
    apply Subtype.ext
    simpa only [hproj] using congrArg proj he
  have hcard_le := Nat.card_le_card_of_injective inj hinj
  have hsum_card : Nat.card ((SA × SB) ⊕ (SB × SA)) = SA.card * SB.card + SB.card * SA.card := by
    simp [Nat.card_eq_fintype_card]
  rw [hsum_card] at hcard_le
  have hprod1 : SA.card * SB.card ≤ 18 := Nat.mul_le_mul hSA hSB
  have hprod2 : SB.card * SA.card ≤ 18 := Nat.mul_le_mul hSB hSA
  omega

/-- Under `TorusKummerWeilBound`, every Wagstaff number `(2^r + 1) / 3` with odd
`r ≥ 11` gives a positive-nullity square grid, including composites. -/
theorem nullitySquare_wagstaff_pos_of_torusKummer_weil
    (hbound : TorusKummerWeilBound) {r : ℕ} (hr : 11 ≤ r) (ho : Odd r) :
    0 < nullitySquare ((2 ^ r + 1) / 3 - 1) :=
  nullitySquare_wagstaff_pos_of_nontrivial_point ho
    (wagstaffCurveHasNontrivialPoint_of_torusKummer_weil hbound hr)

/-- Under `TorusKummerWeilBound`, every prime divisor `p` of `M = 2^r ± 1`
(`r > 0`) whose cofactor `m = M / p` satisfies `16 m⁴ ≤ 2^r` (i.e.
`m ≤ ½ · 2^(r/4)`) gives a positive-nullity grid `d(p - 1) > 0`. For `m = 1`
this holds unconditionally by the Mersenne and Fermat theorems above. -/
theorem nullitySquare_prime_pos_of_torusKummer_weil
    (hbound : TorusKummerWeilBound) {r M p : ℕ} (hr : 0 < r)
    (hM : M ∈ ({2 ^ r - 1, 2 ^ r + 1} : Set ℕ))
    (hp : p.Prime) (hdvd : p ∣ M) (hcof : 16 * (M / p) ^ 4 ≤ 2 ^ r) :
    0 < nullitySquare (p - 1) := by
  let m := M / p
  change 16 * m ^ 4 ≤ 2 ^ r at hcof
  have hm_mul : m * p = M := Nat.div_mul_cancel hdvd
  have h2r_ge2 : 2 ≤ 2 ^ r := by
    simpa using Nat.pow_le_pow_right (n := 2) (by decide) hr
  have hM_bounds : 2 ^ r - 1 ≤ M ∧ M ≤ 2 ^ r + 1 := by
    rcases hM with rfl | rfl <;> omega
  have hM_pos : 0 < M := by omega
  have hm_pos : 1 ≤ m := by
    by_contra! hm0
    rw [Nat.lt_one_iff.mp hm0, zero_mul] at hm_mul
    omega
  have hm_le_m4 : m ≤ m ^ 4 := by
    calc
      m = m * 1 ^ 3 := by ring
      _ ≤ m * m ^ 3 := Nat.mul_le_mul_left m (one_le_pow₀ hm_pos)
      _ = m ^ 4 := by ring
  have hr4 : 4 ≤ r := by
    by_contra! hr3
    have hpow8 : 2 ^ r ≤ 2 ^ 3 := Nat.pow_le_pow_right (n := 2) (by decide) (by omega)
    omega
  have hM_odd : Odd M := by
    rcases hM with rfl | rfl
    · have he := (even_two : Even (2 : ℕ)).pow_of_ne_zero hr.ne'
      rw [Nat.even_iff] at he
      rw [Nat.odd_iff]
      omega
    · exact ((even_two : Even (2 : ℕ)).pow_of_ne_zero hr.ne').add_one
  obtain ⟨hm_odd, hp_odd⟩ := Nat.odd_mul.mp (hm_mul ▸ hM_odd)
  have hp2 : p ≠ 2 := fun h2 => (by decide : ¬Odd 2) (h2 ▸ hp_odd)
  have hp3_ne : p ≠ 3 := by
    intro h3
    subst h3
    change m * 3 = M at hm_mul
    omega
  have hp3 : 3 < p := by
    have := hp.two_le
    omega
  by_cases hm1 : m = 1
  · have hpM : p = M := by simpa [hm1] using hm_mul
    rcases hM with rfl | rfl
    · have h16 : 16 ≤ 2 ^ r := Nat.pow_le_pow_right (n := 2) (by decide) hr4
      rw [hpM]
      exact nullitySquare_mersenne_sub_one_pos (by omega)
    · have hnot_odd : ¬Odd r := by
        intro ho
        have h3M := wagstaff_mul_three ho
        rw [← hpM] at h3M
        have h3dvd : 3 ∣ p := ⟨p / 3, h3M.symm⟩
        exact hp3_ne ((Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp h3dvd).symm
      rw [hpM, Nat.add_sub_cancel]
      exact nullitySquare_two_pow_pos_of_even hr (Nat.not_odd_iff_even.mp hnot_odd)
  · have hm3 : 3 ≤ m := by
      obtain ⟨k, hk⟩ := hm_odd
      omega
    have := torusKummerPoint_finite hM_pos m
    have hc_pos : 0 < Nat.card (TorusKummerPoint M m) := by
      by_contra! hc0
      have hc_eq : Nat.card (TorusKummerPoint M m) = 0 := by omega
      have hw := hbound r m hr hm_odd M hM
      rw [hc_eq, zero_add] at hw
      have h4m_lt : 4 * m < 2 ^ r := by omega
      have h2m_le : 2 * m ≤ 2 * m ^ 2 := by nlinarith
      have hwZ : ((2 ^ r + 1 : ℤ) - 4 * m) ^ 2 ≤
          (2 * (2 * (m : ℤ) ^ 2 - 2 * m + 1)) ^ 2 * (2 ^ r : ℤ) := by
        have h4m_le : 4 * m ≤ 2 ^ r + 1 := by omega
        have h1 : ((2 ^ r + 1 - 4 * m : ℕ) : ℤ) = (2 ^ r + 1 : ℤ) - 4 * m := by
          push_cast [Nat.cast_sub h4m_le]
          ring
        have h2 : ((2 * (2 * m ^ 2 - 2 * m + 1) : ℕ) : ℤ) =
            2 * (2 * (m : ℤ) ^ 2 - 2 * m + 1) := by
          push_cast [Nat.cast_sub h2m_le]
          ring
        have hw' : ((2 ^ r + 1 - 4 * m : ℕ) : ℤ) ^ 2 ≤
            ((2 * (2 * m ^ 2 - 2 * m + 1) : ℕ) : ℤ) ^ 2 * ((2 ^ r : ℕ) : ℤ) := by
          exact_mod_cast hw
        simpa only [h1, h2, Nat.cast_pow, Nat.cast_ofNat] using hw'
      have hcofZ : 16 * (m : ℤ) ^ 4 ≤ (2 ^ r : ℤ) := by exact_mod_cast hcof
      have hm3Z : (3 : ℤ) ≤ m := by exact_mod_cast hm3
      let Q : ℤ := (2 : ℤ) ^ r
      change (Q + 1 - 4 * m) ^ 2 ≤ (2 * (2 * (m : ℤ) ^ 2 - 2 * m + 1)) ^ 2 * Q at hwZ
      change 16 * (m : ℤ) ^ 4 ≤ Q at hcofZ
      have hg_sq : (2 * (2 * (m : ℤ) ^ 2 - 2 * m + 1)) ^ 2 ≤ (4 * (m : ℤ) ^ 2 - 6) ^ 2 := by
        nlinarith [sq_nonneg ((m : ℤ) - 3)]
      have hQ_pos : 0 ≤ Q := by positivity
      have hstep1 : (2 * (2 * (m : ℤ) ^ 2 - 2 * m + 1)) ^ 2 * Q ≤
          (Q - 48 * (m : ℤ) ^ 2 + 36) * Q := by
        refine mul_le_mul_of_nonneg_right ?_ hQ_pos
        nlinarith [hg_sq, hcofZ]
      nlinarith [hwZ, hstep1, sq_nonneg ((m : ℤ) - 3), sq_nonneg (4 * (m : ℤ) - 1)]
    have hne : Nonempty (TorusKummerPoint M m) := Nat.card_pos_iff.mp hc_pos |>.1
    obtain ⟨⟨⟨x, y⟩, hxM, hyM, hxy⟩⟩ := hne
    have ht : (x ^ m) ^ p = 1 := by rwa [← pow_mul, hm_mul]
    have hs : (y ^ m) ^ p = 1 := by rwa [← pow_mul, hm_mul]
    have ht1 : x ^ m ≠ 1 := fun he =>
      reciprocalSum_ne_one_of_prime_pow hp hp3 hs
        (by simpa [he, CharTwo.add_self_eq_zero] using hxy)
    have hs1 : y ^ m ≠ 1 := fun he =>
      reciprocalSum_ne_one_of_prime_pow hp hp3 ht
        (by simpa [he, CharTwo.add_self_eq_zero] using hxy)
    exact nullitySquare_pos_of_root_pair hp_odd ht hs ht1 hs1 hxy

/-- Assuming `TorusKummerWeilBound`, if infinitely many exponents `r > 0` admit
a prime divisor `p` of `2^r - 1` or `2^r + 1` with cofactor `m = M / p`
satisfying `16 m⁴ ≤ 2^r` (for instance `P⁺(2^r ± 1) > 2 · 2^(3r/4)`), then there
are infinitely many prime mad numbers. -/
theorem infinitelyManyPrimeMadNumbers_of_large_torus_divisors
    (hbound : TorusKummerWeilBound)
    (h : {r : ℕ | 0 < r ∧ ∃ M ∈ ({2 ^ r - 1, 2 ^ r + 1} : Set ℕ),
      ∃ p : ℕ, p.Prime ∧ p ∣ M ∧ 16 * (M / p) ^ 4 ≤ 2 ^ r}.Infinite) :
    {p : ℕ | p.Prime ∧ 0 < nullitySquare (p - 1)}.Infinite := by
  rw [Set.infinite_iff_exists_gt]
  intro a
  obtain ⟨r, ⟨hr0, M, hM, p, hp, hdvd, hcof⟩, hr_gt⟩ := h.exists_gt (a ^ 4)
  refine ⟨p, ⟨hp, nullitySquare_prime_pos_of_torusKummer_weil hbound hr0 hM hp hdvd hcof⟩, ?_⟩
  let m := M / p
  change 16 * m ^ 4 ≤ 2 ^ r at hcof
  have hm_mul : m * p = M := Nat.div_mul_cancel hdvd
  have h2r_ge2 : 2 ≤ 2 ^ r := by
    simpa using Nat.pow_le_pow_right (n := 2) (by decide) hr0
  have h2r_le_2M : 2 ^ r ≤ 2 * M := by
    rcases hM with rfl | rfl <;> omega
  have hpow4 : (2 ^ r) ^ 4 ≤ 2 ^ r * p ^ 4 := by
    calc
      (2 ^ r) ^ 4 ≤ (2 * M) ^ 4 := Nat.pow_le_pow_left h2r_le_2M 4
      _ = (16 * m ^ 4) * p ^ 4 := by rw [← hm_mul]; ring
      _ ≤ 2 ^ r * p ^ 4 := Nat.mul_le_mul_right (p ^ 4) hcof
  have h2r_pos : 0 < 2 ^ r := by positivity
  have hpow3 : (2 ^ r) ^ 3 ≤ p ^ 4 := by
    apply Nat.le_of_mul_le_mul_left _ h2r_pos
    simpa only [pow_succ'] using hpow4
  have hr_lt_pow : r < 2 ^ r := Nat.lt_two_pow_self
  have h2r_le_cube : 2 ^ r ≤ (2 ^ r) ^ 3 := by
    calc
      2 ^ r = 2 ^ r * 1 ^ 2 := by ring
      _ ≤ 2 ^ r * (2 ^ r) ^ 2 := Nat.mul_le_mul_left _ (one_le_pow₀ h2r_pos)
      _ = (2 ^ r) ^ 3 := by ring
  have ha4_lt : a ^ 4 < p ^ 4 := by omega
  by_contra! hle
  have := Nat.pow_le_pow_left hle 4
  omega

end TorusKummer

end LightsOutNumberTheory
