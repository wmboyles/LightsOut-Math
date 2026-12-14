import Mathlib.Algebra.Polynomial.Bivariate
import Mathlib.RingTheory.Polynomial.Resultant.Basic
import Mathlib.Tactic.ComputeDegree
import LightsOut.NumberTheory.PrimePowerStabilization

/-! The signed-cube obstruction of `tex/ai_gen/prime_power_endpoint/signed_cube.tex`.

We use the four Frobenius iterates from the manuscript, but eliminate their
trace coordinates by a bivariate resultant instead of counting points on
auxiliary curves. A single specialization over `𝔽₈` proves the resultant is
nonzero. The resulting degree bound allows a finite gcd check, without
factoring any Mersenne numbers or assuming a list of Wieferich primes. -/

namespace LightsOutNumberTheory

open Polynomial
open scoped Polynomial.Bivariate

namespace SignedCube

section Polynomials

variable {R : Type*} [CommRing R]

private def cube (x : R) : R := x ^ 3 + x

/-- Eliminate `t` from `t² + abt + (a+b)² = 0` and the analogous equation
for `t+1, c, d`. Multiplication by the squared difference of the linear
coefficients avoids any nonvanishing assumption on that difference. -/
private def mix (a b c d : R) : R :=
  let u := 1 + c * d + (a + b + c + d) ^ 2
  let v := a * b + c * d
  u ^ 2 + a * b * v * u + (a ^ 2 + b ^ 2) * v ^ 2

private def stepTwo (x y : R) : R :=
  mix (cube (cube x)) (cube y ^ 2) (cube (cube (x + 1))) (cube (y + 1) ^ 2)

private def stepThree (x y : R) : R :=
  mix (cube (cube (cube x)) ^ 2) (cube (cube (cube y)))
    (cube (cube (cube (x + 1))) ^ 2) (cube (cube (cube (y + 1))))

private theorem coeff_swap (p : R[X][Y]) (i j : ℕ) :
    (p.coeff i).coeff j = ((Bivariate.swap p).coeff j).coeff i := by
  induction p using Polynomial.induction_on' with
  | add p q hp hq => rw [map_add, coeff_add, coeff_add, coeff_add, coeff_add, hp, hq]
  | monomial n a =>
    induction a using Polynomial.induction_on' with
    | add p q hp hq => rw [map_add, map_add, coeff_add, coeff_add, coeff_add, coeff_add, hp, hq]
    | monomial m a =>
      simp only [Bivariate.swap_monomial_monomial, coeff_monomial]
      split_ifs <;> simp_all [coeff_monomial]

private theorem coeff_degree_le (p : R[X][Y]) (i : ℕ) :
    (p.coeff i).natDegree ≤ (Bivariate.swap p).natDegree := by
  refine natDegree_le_iff_coeff_eq_zero.mpr fun j hj => ?_
  rw [coeff_swap, coeff_eq_zero_of_natDegree_lt hj, coeff_zero]

/-- Each term of the Sylvester determinant uses `m` coefficients of `q`
and `n` coefficients of `p`. -/
private theorem resultant_degree_le (p q : R[X][Y]) (m n : ℕ) :
    (resultant p q m n).natDegree ≤
      m * (Bivariate.swap q).natDegree + n * (Bivariate.swap p).natDegree := by
  rw [resultant, Matrix.det_apply]
  refine natDegree_sum_le_of_forall_le _ _ fun σ _ => (natDegree_smul_le _ _).trans ?_
  refine (natDegree_prod_le _ _).trans ?_
  rw [Fin.sum_univ_add]
  apply Nat.add_le_add
  · refine (Finset.sum_le_card_nsmul _ _ (Bivariate.swap q).natDegree ?_).trans (by simp)
    intro i _
    simp only [sylvester, Matrix.of_apply, Fin.addCases_left]
    split
    · exact coeff_degree_le _ _
    · simp
  · refine (Finset.sum_le_card_nsmul _ _ (Bivariate.swap p).natDegree ?_).trans (by simp)
    intro i _
    simp only [sylvester, Matrix.of_apply, Fin.addCases_right]
    split
    · exact coeff_degree_le _ _
    · simp

private noncomputable def first : (ZMod 2)[X][Y] := stepTwo (C X) Y
private noncomputable def second : (ZMod 2)[X][Y] := stepThree (C X) Y
private noncomputable def eliminant : (ZMod 2)[X] := resultant first second 24 108

private theorem first_degree : first.natDegree ≤ 24 := by
  dsimp only [first, stepTwo, mix, cube]
  compute_degree

private theorem second_degree : second.natDegree ≤ 108 := by
  dsimp only [second, stepThree, mix, cube]
  compute_degree

private theorem eliminant_degree : eliminant.natDegree ≤ 9072 := by
  have h₁ : (Bivariate.swap first).natDegree ≤ 36 := by
    simp only [first, stepTwo, mix, cube, map_add, map_mul, map_pow, map_one,
      Bivariate.swap_X, Bivariate.swap_Y]
    compute_degree
  have h₂ : (Bivariate.swap second).natDegree ≤ 216 := by
    simp only [second, stepThree, mix, cube, map_add, map_mul, map_pow, map_one,
      Bivariate.swap_X, Bivariate.swap_Y]
    compute_degree
  exact (resultant_degree_le first second 24 108).trans
    (Nat.add_le_add (Nat.mul_le_mul_left 24 h₂) (Nat.mul_le_mul_left 108 h₁))

end Polynomials

section Specialization

variable {K : Type*} [Field K] [CharP K 2]

private theorem specialized_degree (a : K) (ha : a ^ 3 + a + 1 = 0) :
    (stepTwo (C a) X).natDegree = 24 := by
  have h₁ : cube (cube (C a)) = 0 := by
    have : cube (cube a) = 0 := by unfold cube; grind
    simpa only [cube, map_pow, map_add, map_zero] using congrArg (C : K →+* K[X]) this
  have h₂ : cube (cube (C a + 1)) = C ((a + 1) ^ 2) := by
    have : cube (cube (a + 1)) = (a + 1) ^ 2 := by unfold cube; grind
    simpa only [cube, map_pow, map_add, map_one] using congrArg (C : K →+* K[X]) this
  unfold stepTwo
  rw [h₁, h₂]
  dsimp only [mix, cube]
  compute_degree!
  all_goals grind

private theorem specialized_disjoint (a x : K) (ha : a ^ 3 + a + 1 = 0)
    (hf : stepTwo a x = 0) (hg : stepThree a x = 0) : False := by
  have h₁ : cube (cube a) = 0 := by unfold cube; grind
  have h₂ : cube (cube (a + 1)) = (a + 1) ^ 2 := by unfold cube; grind
  have h₃ : cube (cube (cube a)) ^ 2 = 0 := by rw [h₁]; simp [cube]
  have h₄ : cube (cube (cube (a + 1))) ^ 2 = (a + 1) ^ 2 := by rw [h₂]; unfold cube; grind
  rw [stepTwo, h₁, h₂] at hf
  rw [stepThree, h₃, h₄] at hg
  have reduce (b c d : K) (h : mix 0 b c d = 0) :
      (1 + b) ^ 2 + c ^ 2 + d ^ 2 + c * d * (1 + b) = 0 := by
    apply CharTwo.sq_injective
    simp only [mix] at h
    grind
  have hf' := reduce _ _ _ hf
  have hg' := reduce _ _ _ hg
  clear hf hg h₁ h₂ h₃ h₄
  unfold cube at hf' hg'
  grind

omit [CharP K 2] in
private theorem map_first [Algebra (ZMod 2) K] (a : K) :
    first.map (aeval a).toRingHom = stepTwo (C a) X := by
  simp [first, stepTwo, mix, cube]

omit [CharP K 2] in
private theorem map_second [Algebra (ZMod 2) K] (a : K) :
    second.map (aeval a).toRingHom = stepThree (C a) X := by
  simp [second, stepThree, mix, cube]

private theorem eliminant_ne_zero : eliminant ≠ 0 := by
  let L := AlgebraicClosure (ZMod 2)
  obtain ⟨a, ha⟩ := IsAlgClosed.exists_root (X ^ 3 + X + 1 : L[X]) (by
    have : (X ^ 3 + X + 1 : L[X]).natDegree = 3 := by compute_degree!
    exact fun h => by rw [natDegree_eq_of_degree_eq_some h] at this; contradiction)
  simp only [IsRoot.def, eval_add, eval_pow, eval_X, eval_one] at ha
  let f := stepTwo (C a) X
  let g := stepThree (C a) X
  have hf : f.natDegree = 24 := specialized_degree a ha
  have hg : g.natDegree ≤ 108 := by
    dsimp only [g]
    rw [← map_second]
    exact natDegree_map_le.trans second_degree
  have hcop : IsCoprime f g := by
    refine (isCoprime_iff_aeval_ne_zero_of_isAlgClosed L L f g).mpr fun x => ?_
    by_contra! h
    apply specialized_disjoint a x ha
    · simpa [f, stepTwo, mix, cube] using h.1
    · simpa [g, stepThree, mix, cube] using h.2
  intro h
  have he := congrArg (aeval a).toRingHom h
  rw [eliminant, ← resultant_map_map, map_first, map_second, map_zero] at he
  change resultant f g 24 108 = 0 at he
  rw [← hf, ← Nat.add_sub_of_le hg, resultant_add_right_deg _ _ _ _ _ le_rfl] at he
  have hf0 : f ≠ 0 := fun h0 => by simp [h0] at hf
  exact mul_ne_zero (pow_ne_zero _ (by rw [coeff_natDegree]; exact leadingCoeff_ne_zero.mpr hf0))
    (resultant_ne_zero f g hcop) he

omit [CharP K 2] in
private theorem degree_le_of_steps [Algebra (ZMod 2) K] (x y : K)
    (h₂ : stepTwo x y = 0) (h₃ : stepThree x y = 0) :
    (minpoly (ZMod 2) x).natDegree ≤ 9072 := by
  refine (natDegree_le_of_dvd (minpoly.dvd (ZMod 2) x ?_) eliminant_ne_zero).trans
    eliminant_degree
  obtain ⟨u, v, _, _, h⟩ := exists_mul_add_mul_eq_C_resultant first second
    first_degree second_degree (Or.inl (by decide))
  have he := congrArg (fun p => eval y (p.map (aeval x).toRingHom)) h
  have hf : eval y (stepTwo (C x) X) = 0 := by simpa [stepTwo, mix, cube] using h₂
  have hg : eval y (stepThree (C x) X) = 0 := by simpa [stepThree, mix, cube] using h₃
  simp only [Polynomial.map_add, Polynomial.map_mul, map_first, map_second, map_C,
    eval_add, eval_mul, hf, hg, zero_mul, add_zero, eval_C] at he
  exact he.symm

end Specialization

section Iterates

variable {K : Type*} [Field K]

private theorem zpow_congr {N : ℕ} {z : K} (hz : z ^ N = 1) (hz0 : z ≠ 0)
    {i j : ℤ} (h : (i : ZMod N) = j) : z ^ i = z ^ j := by
  obtain ⟨q, hq⟩ := (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ _).mp h
  rw [show j = i + N * q by omega, zpow_add₀ hz0, zpow_mul, zpow_natCast, hz, one_zpow, mul_one]

variable [CharP K 2]

private theorem reciprocalSum_cube (x : K) :
    reciprocalSum (x ^ 3) = cube (reciprocalSum x) := by
  by_cases hx : x = 0
  · simp [hx, reciprocalSum, cube]
  unfold reciprocalSum cube
  field_simp
  grind

private theorem reciprocalSum_square (x : K) :
    reciprocalSum (x ^ 2) = reciprocalSum x ^ 2 := by
  simpa using reciprocalSum_frobenius x 1

private theorem signed_step {r : ℕ} {e : ℤ} (he : e = 2 ^ r ∨ e = -(2 ^ r))
    {u v : K} (h : reciprocalSum u + 1 = reciprocalSum v) :
    reciprocalSum (u ^ e) + 1 = reciprocalSum (v ^ e) := by
  have hpow (z : K) : reciprocalSum (z ^ e) = reciprocalSum z ^ (2 ^ r) := by
    have hcast : (2 : ℤ) ^ r = ((2 ^ r : ℕ) : ℤ) := by norm_cast
    rcases he with h' | h'
    · rw [h', hcast, zpow_natCast, reciprocalSum_frobenius]
    · rw [h', hcast, zpow_neg, zpow_natCast, ← reciprocalSum_frobenius]
      simp [reciprocalSum, add_comm]
  rw [hpow, hpow, ← h, add_pow_char_pow, one_pow]

private theorem mixed_step {N : ℕ} {u v : K} (hu : u ^ N = 1) (hv : v ^ N = 1)
    (hu0 : u ≠ 0) (hv0 : v ≠ 0) (e i : ℤ) (m n : ℕ)
    (hmod : (i : ZMod N) + m = e * (n : ZMod N))
    (hrel : reciprocalSum (u ^ i) + 1 = reciprocalSum (v ^ i)) :
    mix (reciprocalSum (u ^ m)) (reciprocalSum ((u ^ e) ^ n))
      (reciprocalSum (v ^ m)) (reciprocalSum ((v ^ e) ^ n)) = 0 := by
  have law (z : K) (hz : z ^ N = 1) (hz0 : z ≠ 0) :
      let a := reciprocalSum (z ^ m)
      let b := reciprocalSum ((z ^ e) ^ n)
      let t := reciprocalSum (z ^ i)
      t ^ 2 + a * b * t + (a + b) ^ 2 = 0 := by
    have heq : z ^ i * z ^ m = (z ^ e) ^ n := by
      rw [← zpow_natCast, ← zpow_add₀ hz0, ← zpow_natCast, ← zpow_mul]
      apply zpow_congr hz hz0
      push_cast
      exact hmod
    have hxy (x y : K) (hx : x ≠ 0) (hy : y ≠ 0) :
        reciprocalSum x ^ 2 + reciprocalSum y * reciprocalSum (x * y) * reciprocalSum x +
          (reciprocalSum y + reciprocalSum (x * y)) ^ 2 = 0 := by
      unfold reciprocalSum
      field_simp
      grind
    have h := hxy (z ^ i) (z ^ m) (zpow_ne_zero _ hz0) (pow_ne_zero _ hz0)
    rwa [heq] at h
  have elim (a b c d t : K) (h : t ^ 2 + a * b * t + (a + b) ^ 2 = 0)
      (h' : (t + 1) ^ 2 + c * d * (t + 1) + (c + d) ^ 2 = 0) : mix a b c d = 0 := by
    have huv : 1 + c * d + (a + b + c + d) ^ 2 = (a * b + c * d) * t := by grind
    dsimp only [mix]
    rw [huv, ← CharTwo.add_sq]
    linear_combination (a * b + c * d) ^ 2 * h
  apply elim _ _ _ _ _ (law u hu hu0)
  rw [hrel]
  exact law v hv hv0

/-- For `(e - 3)² = 0` the next two powers of `e` are `6e - 9` and
`27e - 54`. Thus four signed Frobenius iterates give two equations in
the first two traces. -/
private theorem order_bound {p N r : ℕ} {e : ℤ} (hodd : Odd N)
    (he : e = 2 ^ r ∨ e = -(2 ^ r)) (hsq : ((e : ZMod N) - 3) ^ 2 = 0)
    {u v : K} (hu : u ^ N = 1) (hv : v ^ N = 1) (hu0 : u ≠ 0) (hv0 : v ≠ 0)
    (hpu : p ∣ orderOf u) (hord : 1 < orderOf u)
    (h : reciprocalSum u + 1 = reciprocalSum v) :
    orderOf (2 : ZMod p) ≤ 18144 := by
  have h₁ := signed_step he h
  have h₂ := signed_step he h₁
  have h₃ := signed_step he h₂
  simp only [← zpow_mul] at h₂ h₃
  have hmix₂ := mixed_step hu hv hu0 hv0 e (e * e) 9 6
    (by push_cast; linear_combination hsq) h₂
  have hmix₃ := mixed_step hu hv hu0 hv0 e (e * e * e) 54 27
    (by push_cast; linear_combination ((e : ZMod N) + 6) * hsq) h₃
  let := ZMod.algebra K 2
  have hdeg : (minpoly (ZMod 2) (reciprocalSum u)).natDegree ≤ 9072 := by
    apply degree_le_of_steps _ (reciprocalSum (u ^ e))
    · simpa only [stepTwo, show (9 : ℕ) = 3 * 3 by decide, show (6 : ℕ) = 3 * 2 by decide,
        pow_mul, reciprocalSum_square, reciprocalSum_cube, ← h, ← h₁] using hmix₂
    · simpa only [stepThree, show (54 : ℕ) = 3 * 3 * 3 * 2 by decide,
        show (27 : ℕ) = 3 * 3 * 3 by decide, pow_mul, reciprocalSum_square,
        reciprocalSum_cube, ← h, ← h₁] using hmix₃
  have ho := Odd.of_dvd_nat hodd (orderOf_dvd_of_pow_eq_one hu)
  have hi := isIntegral_add_inv_of_orderOf u (by omega : 0 < orderOf u) rfl
  rw [reciprocalSum, ← IntermediateField.adjoin.finrank hi,
    finrank_adjoin_add_inv_eq_signedOrder hord ho rfl] at hdeg
  have hdiv : orderOf (2 : ZMod p) ∣ orderOf (2 : ZMod (orderOf u)) := by
    rw [orderOf_dvd_iff_pow_eq_one, zmod_two_pow_eq_one_iff]
    exact hpu.trans ((zmod_two_pow_eq_one_iff _ _).mp (pow_orderOf_eq_one _))
  have hc := Nat.coprime_two_left.mpr ho
  have hd := hdiv.trans (signedOrder_dvd_orderOf_and_dvd_two_mul 2 (orderOf u) hc).2
  exact (Nat.le_of_dvd (Nat.mul_pos (by decide) (signedOrder_spec _ _ hc).1) hd).trans
    (Nat.mul_le_mul_left 2 hdeg)

end Iterates

section Arithmetic

/-- A prime dividing both `g` and `a/g` is the only possible obstruction
to lifting divisibility of `9^f - 1` to the full `p`-part of `a`. -/
private def checkDegree (f : ℕ) : Bool :=
  f % 3 == 0 || f % 8 == 4 ||
    let a := 2 ^ f - 1
    let g := Nat.gcd a (9 ^ f - 1)
    let d := Nat.gcd g (a / g)
    decide (d ≤ f) || (2 ^ (f / 2) - 1) % d == 0

set_option maxHeartbeats 800000 in
-- Check the whole degree range in the kernel, including the large integer gcds.
private theorem checked : (List.range 18145).all checkDegree = true := by decide +kernel

private theorem lift_dvd {p k f : ℕ} (hp : p.Prime) (hk : 0 < k)
    (hord : orderOf (2 : ZMod p) = f) (hf : 0 < f) (hfp : f < p) (hbound : f ≤ 18144)
    (hthree : ¬3 ∣ f) (hfour : f % 8 ≠ 4)
    (ha : p ^ k ∣ 2 ^ f - 1) (hb : p ∣ 9 ^ f - 1) :
    p ^ k ∣ 9 ^ f - 1 := by
  let a := 2 ^ f - 1
  let g := Nat.gcd a (9 ^ f - 1)
  let d := Nat.gcd g (a / g)
  have hp' : p ∣ p ^ k := dvd_pow_self _ hk.ne'
  have hg : p ∣ g := Nat.dvd_gcd (hp'.trans ha) hb
  have ha0 : 0 < a := Nat.sub_pos_of_lt (Nat.one_lt_pow hf.ne' (by decide))
  have hd0 : 0 < d := Nat.gcd_pos_of_pos_left _ (Nat.gcd_pos_of_pos_left _ ha0)
  have hcheck : d ≤ f ∨ d ∣ 2 ^ (f / 2) - 1 := by
    have h := List.all_eq_true.mp checked f (List.mem_range.mpr (by omega))
    simpa only [checkDegree, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq,
      ← Nat.dvd_iff_mod_eq_zero, hthree, hfour, false_or] using h
  have hn : ¬p ∣ a / g := by
    intro h
    have hd : p ∣ d := Nat.dvd_gcd hg h
    rcases hcheck with hle | hdvd
    · exact (not_le_of_gt hfp) ((Nat.le_of_dvd hd0 hd).trans hle)
    · have h₂ : f ∣ f / 2 := by
        rw [← hord, orderOf_dvd_iff_pow_eq_one, zmod_two_pow_eq_one_iff, hord]
        exact hd.trans hdvd
      have hpa : p ≤ a := Nat.le_of_dvd ha0 (hp'.trans ha)
      have hf₂ : 1 < f := by
        by_contra! hle
        have := hp.one_lt
        simp [a, show f = 1 by omega] at hpa
        omega
      exact (Nat.not_dvd_of_pos_of_lt (by omega) (Nat.div_lt_self hf (by decide))) h₂
  have hmul : p ^ k ∣ a / g * g := by rw [Nat.div_mul_cancel (Nat.gcd_dvd_left _ _)]; exact ha
  exact (((hp.coprime_iff_not_dvd.mpr hn).pow_left k).dvd_of_dvd_mul_left hmul).trans
    (Nat.gcd_dvd_right _ _)

private theorem signed_period {N r n : ℕ} {e : ℤ} (he : e = 2 ^ r ∨ e = -(2 ^ r))
    (hn : Even n) (h₂ : (2 : ZMod N) ^ n = 1) : (e : ZMod N) ^ n = 1 := by
  have h : ((2 : ZMod N) ^ r) ^ n = 1 := by rw [pow_right_comm, h₂, one_pow]
  rcases he with he | he
  · rw [he]; push_cast; exact h
  · rw [he]; push_cast; rw [hn.neg_pow]; exact h

/-- Two roots of `X^n - 1` agreeing modulo `p` agree modulo `p^b` when
`p ∤ n`. We only need this at the root `3`. -/
private theorem lift_three {p b n : ℕ} (hp : p.Prime) (hp5 : 5 < p) (hn : ¬p ∣ n)
    {e : ℤ} (he : (e : ZMod p) = 3) (he' : (e : ZMod (p ^ b)) ^ n = 1)
    (h3 : (3 : ZMod (p ^ b)) ^ n = 1) : (e : ZMod (p ^ b)) = 3 := by
  have hxy : (p : ℤ) ∣ 3 - e := by
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast
    rw [he, sub_self]
  have hx : ¬(p : ℤ) ∣ (3 : ℤ) := by
    exact_mod_cast Nat.not_dvd_of_pos_of_lt (by decide : 0 < 3) (by omega : 3 < p)
  have h : (p : ℤ) ^ b ∣ 3 - e := by
    rw [pow_dvd_iff_le_emultiplicity,
      ← emultiplicity_pow_sub_pow_of_prime (Nat.prime_iff_prime_int.mp hp) hxy hx
        (Int.natCast_dvd_natCast.not.mpr hn), ← pow_dvd_iff_le_emultiplicity,
      ← Int.natCast_pow, ← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast
    rw [he', h3, sub_self]
  rw [← Int.natCast_pow, ← ZMod.intCast_zmod_eq_zero_iff_dvd] at h
  push_cast at h
  exact (sub_eq_zero.mp h).symm

private theorem signed_exponent {p r : ℕ}
    (h : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3) :
    ∃ e : ℤ, (e = 2 ^ r ∨ e = -(2 ^ r)) ∧ (e : ZMod p) = 3 := by
  rcases h with h | h
  · exact ⟨2 ^ r, Or.inl rfl, by push_cast; exact h⟩
  · exact ⟨-(2 ^ r), Or.inr rfl, by push_cast; rw [h, neg_neg]⟩

private theorem eq_three {p k r : ℕ} (hp : p.Prime) (hp5 : 5 < p) (hk : 0 < k)
    (hc : k ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (hthree : ¬3 ∣ orderOf (2 : ZMod p)) (hfour : orderOf (2 : ZMod p) % 8 ≠ 4)
    (hbound : orderOf (2 : ZMod p) ≤ 18144)
    {e : ℤ} (he : e = 2 ^ r ∨ e = -(2 ^ r)) (hmod : (e : ZMod p) = 3) :
    (e : ZMod (p ^ k)) = 3 := by
  let f := orderOf (2 : ZMod p)
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  have hf : 0 < f := two_order_pos hp hodd
  have hfp : f < p := by
    let : Fact p.Prime := ⟨hp⟩
    have h2 : (2 : ZMod p) ≠ 0 := ((ZMod.isUnit_iff_coprime 2 p).mpr
      (Nat.coprime_two_left.mpr hodd)).ne_zero
    have : f ≤ p - 1 := Nat.le_of_dvd (by omega) (ZMod.orderOf_dvd_card_sub_one h2)
    omega
  have ha : p ^ k ∣ 2 ^ f - 1 :=
    (padicValNat_dvd_iff_le_of_ne_one hp.ne_one
      (Nat.sub_pos_of_lt (Nat.one_lt_pow hf.ne' (by decide))).ne').mpr hc
  have hperiod {N : ℕ} (hd : N ∣ 2 ^ f - 1) : (e : ZMod N) ^ (2 * f) = 1 :=
    signed_period he (even_two_mul _) (by
      rw [pow_mul', (zmod_two_pow_eq_one_iff _ _).mpr hd, one_pow])
  have h9 (N : ℕ) : N ∣ 9 ^ f - 1 ↔ (3 : ZMod N) ^ (2 * f) = 1 := by
    rw [← ZMod.natCast_eq_zero_iff, Nat.cast_sub (one_le_pow₀ (by decide)), Nat.cast_one,
      Nat.cast_pow, sub_eq_zero, pow_mul, show (3 : ZMod N) ^ 2 = ↑(9 : ℕ) by norm_num]
  have hb : p ∣ 9 ^ f - 1 := (h9 p).mpr (by
    rw [← hmod]
    exact hperiod ((dvd_pow_self _ hk.ne').trans ha))
  have hn : ¬p ∣ 2 * f := by
    rw [hp.dvd_mul]
    exact not_or.mpr ⟨Nat.not_dvd_of_pos_of_lt (by decide) (by omega),
      Nat.not_dvd_of_pos_of_lt hf hfp⟩
  exact lift_three hp hp5 hn hmod (hperiod ha)
    ((h9 _).mp (lift_dvd hp hk rfl hf hfp hbound hthree hfour ha hb))

private theorem signed_lift {p k r : ℕ} (hp : p.Prime) (hp5 : 5 < p)
    (hc : k ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (hkb : k ≤ 2 * padicValNat p (3 ^ (p - 1) - 1))
    (h : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3) :
    ∃ e : ℤ, (e = 2 ^ r ∨ e = -(2 ^ r)) ∧ (e : ZMod p) = 3 ∧
      ((e : ZMod (p ^ k)) - 3) ^ 2 = 0 := by
  obtain ⟨e, he, hmod⟩ := signed_exponent h
  refine ⟨e, he, hmod, ?_⟩
  let b := min k (padicValNat p (3 ^ (p - 1) - 1))
  have hpow (x : ℕ) (hx : 1 < x) (hb : b ≤ padicValNat p (x ^ (p - 1) - 1)) :
      (x : ZMod (p ^ b)) ^ (p - 1) = 1 := by
    have hpos := Nat.one_lt_pow (by omega : p - 1 ≠ 0) hx
    have hd := (padicValNat_dvd_iff_le_of_ne_one hp.ne_one (Nat.sub_pos_of_lt hpos).ne').mpr hb
    rwa [← ZMod.natCast_eq_zero_iff, Nat.cast_sub hpos.le, Nat.cast_one, Nat.cast_pow,
      sub_eq_zero] at hd
  rw [← padicValNat_two_pow_sub_one_eq_orderOf hp (hp.odd_of_ne_two (by omega))] at hc
  have h₂ : (2 : ZMod (p ^ b)) ^ (p - 1) = 1 := by
    simpa using hpow 2 (by decide) ((min_le_left _ _).trans hc)
  have h₃ : (3 : ZMod (p ^ b)) ^ (p - 1) = 1 := by
    exact_mod_cast hpow 3 (by decide) (min_le_right _ _)
  have hlift := lift_three hp hp5 (Nat.not_dvd_of_pos_of_lt (by omega) (by omega)) hmod
    (signed_period he (hp.even_sub_one (by omega)) h₂) h₃
  have hd : ((p ^ b : ℕ) : ℤ) ∣ e - 3 := by
    rw [← ZMod.intCast_zmod_eq_zero_iff_dvd]
    push_cast
    exact sub_eq_zero.mpr hlift
  have hd' := pow_dvd_pow_of_dvd hd 2
  rw [← Int.natCast_pow, ← pow_mul, mul_comm b] at hd'
  have hdiv := (Int.natCast_dvd_natCast.mpr (pow_dvd_pow p (by omega : k ≤ 2 * b))).trans hd'
  rw [← ZMod.intCast_zmod_eq_zero_iff_dvd] at hdiv
  push_cast at hdiv
  exact hdiv

end Arithmetic

end SignedCube

open SignedCube in
/-- In the degree range of the gcd certificate, the signed cube lifts all
the way to the base-two depth. Thus the base-three depth is at least as
large, without assuming the existence of a point on the trace curve. -/
theorem two_depth_le_three_depth_of_signed_cube_of_small_order {p r : ℕ}
    (hp : p.Prime) (hp5 : 5 < p) (hthree : ¬3 ∣ orderOf (2 : ZMod p))
    (htwo : padicValNat 2 (orderOf (2 : ZMod p)) ≠ 2)
    (hbound : orderOf (2 : ZMod p) ≤ 18144)
    (hs : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3) :
    padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ≤ padicValNat p (3 ^ (p - 1) - 1) := by
  let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  have hc : 0 < c := one_le_padicValNat_two_pow_orderOf hp hodd
  have hfour : orderOf (2 : ZMod p) % 8 ≠ 4 := by
    intro h
    have hn := (two_order_pos hp hodd).ne'
    have h4 : 2 ^ 2 ∣ orderOf (2 : ZMod p) := by norm_num; omega
    have h8 : ¬2 ^ 3 ∣ orderOf (2 : ZMod p) := by norm_num; omega
    rw [padicValNat_dvd_iff_le hn] at h4 h8
    omega
  obtain ⟨e, he, hmod⟩ := signed_exponent hs
  have he3 := eq_three hp hp5 hc le_rfl hthree hfour hbound he hmod
  have h₂ : (2 : ZMod (p ^ c)) ^ (p - 1) = 1 := by
    rw [zmod_two_pow_eq_one_iff, padicValNat_dvd_iff_le_of_ne_one hp.ne_one
      (Nat.sub_pos_of_lt (Nat.one_lt_pow (by omega : p - 1 ≠ 0) (by decide : (1 : ℕ) < 2))).ne',
      padicValNat_two_pow_sub_one_eq_orderOf hp hodd]
  have h₃ : (3 : ZMod (p ^ c)) ^ (p - 1) = 1 := by
    rw [← he3]
    exact signed_period he (hp.even_sub_one (by omega)) h₂
  have hpos : 1 < (3 : ℕ) ^ (p - 1) := Nat.one_lt_pow (by omega) (by decide)
  rw [← padicValNat_dvd_iff_le_of_ne_one hp.ne_one (Nat.sub_pos_of_lt hpos).ne',
    ← ZMod.natCast_eq_zero_iff, Nat.cast_sub hpos.le, Nat.cast_one, Nat.cast_pow, sub_eq_zero]
  exact_mod_cast h₃

open SignedCube in
/-- If `3` is a signed power of two modulo `p`, there is no five-term relation
through level `2 v_p(3^(p-1) - 1)` on the Wieferich plateau. The orders of
the two coordinates need not agree. -/
theorem not_five_term_of_signed_cube {K : Type*} [Field K] [CharP K 2] {p k r : ℕ}
    (hp : p.Prime) (hp5 : 5 < p) (hk : 0 < k)
    (hc : k ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (hkb : k ≤ 2 * padicValNat p (3 ^ (p - 1) - 1))
    (hs : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3)
    {u v : K} (hu : u ^ (p ^ k) = 1) (hv : v ^ (p ^ k) = 1)
    (h : (u + u⁻¹) + 1 = v + v⁻¹) : False := by
  let f := orderOf (2 : ZMod p)
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  by_cases hthree : 3 ∣ f
  · exact not_five_term_of_three_dvd_orderOf hp (by omega) hthree hk hu hv h
  by_cases hfour : f % 8 = 4
  · exact not_five_term_of_orderOf_eq_four_mul (r := f / 4) hp hodd (by omega)
      (Nat.odd_iff.mpr (by omega)) (show f = 4 * (f / 4) by omega) hk hu hv h
  have hu0 : u ≠ 0 := by rintro rfl; simp [zero_pow (pow_pos hp.pos k).ne'] at hu
  have hv0 : v ≠ 0 := by rintro rfl; simp [zero_pow (pow_pos hp.pos k).ne'] at hv
  change reciprocalSum u + 1 = reciprocalSum v at h
  have hu1 : u ≠ 1 := by
    intro h1
    have hv3 := orderOf_eq_three_of_reciprocalSum_eq_one
      (show reciprocalSum v = 1 by rw [← h, h1]; simp [reciprocalSum, CharTwo.add_self_eq_zero])
    have hd : 3 ∣ p ^ k := hv3 ▸ orderOf_dvd_of_pow_eq_one hv
    have := (Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp (Nat.prime_three.dvd_of_dvd_pow hd)
    omega
  obtain ⟨j, _, hj⟩ := (Nat.dvd_prime_pow hp).mp (orderOf_dvd_of_pow_eq_one hu)
  have hj0 : j ≠ 0 := by rintro rfl; exact hu1 (orderOf_eq_one_iff.mp (by simpa using hj))
  have hpu : p ∣ orderOf u := hj ▸ dvd_pow_self p hj0
  have hord : 1 < orderOf u := hj ▸ Nat.one_lt_pow hj0 hp.one_lt
  obtain ⟨e, he, hmod, hsq⟩ := signed_lift hp hp5 hc hkb hs
  have hbound := order_bound (Odd.pow hodd) he hsq hu hv hu0 hv0 hpu hord h
  have he3 := eq_three hp hp5 hk hc hthree hfour hbound he hmod
  have hcube (z : K) (hz : z ^ (p ^ k) = 1) (hz0 : z ≠ 0) :
      z ^ e = z ^ (3 : ℕ) := by
    rw [← zpow_natCast]
    exact zpow_congr hz hz0 (by push_cast; exact he3)
  have h' := signed_step he h
  rw [hcube u hu hu0, hcube v hv hv0, reciprocalSum_cube, reciprocalSum_cube, ← h] at h'
  have hquad : reciprocalSum u ^ 2 + reciprocalSum u + 1 = 0 := by unfold cube at h'; grind
  have hu5 : u ^ 5 = 1 := by
    unfold reciprocalSum at hquad
    field_simp at hquad
    grind
  exact Nat.not_dvd_of_pos_of_lt (by decide) hp5 (hpu.trans (orderOf_dvd_of_pow_eq_one hu5))

/-- Signed-cube theorem: for `3 ≡ ±2^r (mod p)`, zero nullity holds
through level `2 v_p(3^(p-1) - 1)`, and forever if the plateau ends by then. -/
theorem nullitySquare_prime_pow_eq_zero_of_signed_cube {p k r : ℕ}
    (hp : p.Prime) (hp5 : 5 < p) (hk : 0 < k)
    (hkb : min k (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)) ≤
      2 * padicValNat p (3 ^ (p - 1) - 1))
    (hs : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3) :
    nullitySquare (p ^ k - 1) = 0 := by
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
  have heq : nullitySquare (p ^ k - 1) = nullitySquare (p ^ min k c - 1) := by
    rcases le_total k c with h | h
    · rw [min_eq_left h]
    · rw [min_eq_right h]
      exact nullitySquare_prime_pow_eq_plateau hp hodd h
  rw [heq]
  have hj : 0 < min k c := lt_min hk (one_le_padicValNat_two_pow_orderOf hp hodd)
  exact nullitySquare_sub_one_eq_zero_of_no_five_term (Odd.pow hodd) fun _ _ _ _ hu hv h =>
    not_five_term_of_signed_cube hp hp5 hj (min_le_right _ _) hkb hs hu hv h

/-- The endpoint equality in the signed-cube range. -/
theorem nullitySquare_prime_pow_eq_of_signed_cube {p k r : ℕ}
    (hp : p.Prime) (hp5 : 5 < p) (hk : 1 ≤ k)
    (hkb : min k (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)) ≤
      2 * padicValNat p (3 ^ (p - 1) - 1))
    (hs : (2 : ZMod p) ^ r = 3 ∨ (2 : ZMod p) ^ r = -3) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  have h₁ := nullitySquare_prime_pow_eq_zero_of_signed_cube (k := 1) hp hp5 (by decide)
    ((min_le_min_right _ hk).trans hkb) hs
  rw [pow_one] at h₁
  exact (nullitySquare_prime_pow_eq_zero_of_signed_cube hp hp5 hk hkb hs).trans h₁.symm

end LightsOutNumberTheory
