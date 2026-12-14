import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure
import Mathlib.Tactic.NormNum.Prime
import LightsOut.NumberTheory.FieldExtensionDegree
import LightsOut.NumberTheory.FieldTraceRoots
import LightsOut.Fibonacci.GridTiling
import LightsOut.Fibonacci.Roots
import LightsOut.Nullity.Exact
import LightsOut.Nullity.Recurrence
import LightsOut.NumberTheory.PrimePowerEndpoint
import LightsOut.NumberTheory.PrimePowerOrder
import LightsOut.NumberTheory.SignedOrderPrimePower

/-! Prime-power stabilization of square-grid nullity, Theorem 4.12 and
Corollary 4.13 of `finite_fields.tex`, and the reduction of all-level
stabilization to the five-term endpoint statement of `five_term_plateau.tex`. -/

namespace LightsOutNumberTheory

open Polynomial IntermediateField GridFibonacci

theorem orderOf_two_zmod_congr {m n : ℕ} (h : m = n) :
    orderOf (2 : ZMod m) = orderOf (2 : ZMod n) := by
  subst h
  rfl

theorem signedOrder_two_congr {m n : ℕ} (h : m = n)
    (hm : (2 : ℕ).Coprime m) (hn : (2 : ℕ).Coprime n) :
    signedOrder 2 m hm = signedOrder 2 n hn := by
  subst h
  rfl

/-- The signed order of two modulo `p^j` grows by `p^(j - c)` beyond the
Wieferich plateau `c = v_p(2^(ord_p(2)) - 1)`. -/
theorem signedOrder_two_prime_pow_eq {p j : ℕ} (hp : p.Prime)
    (hodd : Odd p) (hj : 0 < j) :
    signedOrder 2 (p ^ j) (two_coprime_odd_pow hodd j) =
      signedOrder 2 p (Nat.coprime_two_left.mpr hodd) *
        p ^ (j - padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)) := by
  have h1 := signedOrder_two_prime_pow hp hodd (by decide : 0 < 1)
  rw [signedOrder_two_congr (pow_one p) (two_coprime_odd_pow hodd 1)
      (Nat.coprime_two_left.mpr hodd),
    orderOf_two_zmod_congr (pow_one p)] at h1
  have hj_eq := signedOrder_two_prime_pow hp hodd hj
  have hord := orderOf_two_mod_prime_pow hp hodd hj
  let h := orderOf (2 : ZMod p)
  let m := p ^ (j - padicValNat p (2 ^ h - 1))
  change signedOrder 2 p (Nat.coprime_two_left.mpr hodd) =
    if Even h then h / 2 else h at h1
  change orderOf (2 : ZMod (p ^ j)) = h * m at hord
  have hm_odd : Odd m := Odd.pow hodd
  have heven_iff : Even (h * m) ↔ Even h := by
    rw [Nat.even_mul]
    simp [Nat.not_even_iff_odd.mpr hm_odd]
  rw [hj_eq, hord, h1]
  change (if Even (h * m) then h * m / 2 else h * m) =
    (if Even h then h / 2 else h) * m
  by_cases he : Even h
  · simp only [ite_eq_left he, ite_eq_left (heven_iff.mpr he)]
    obtain ⟨k, hk⟩ := even_iff_exists_two_mul.mp he
    rw [hk, show 2 * k * m = 2 * (k * m) by ring,
      Nat.mul_div_right (k * m) (by decide : 0 < 2),
      Nat.mul_div_right k (by decide : 0 < 2)]
  · simp only [ite_eq_right he,
      ite_eq_right (fun hm' => he (heven_iff.mp hm'))]

/-- For an element `z` of exact order `M` in a field, if `p ∣ M / p`,
`M / p ∣ 2^H - 1`, and `¬ M ∣ 2^H - 1`, then the `p`-step Frobenius-orbit sum
`∑_{t < p} z^(2^(H * t))` vanishes. -/
theorem sum_frobenius_step_eq_zero_general {K : Type*} [Field K]
    {p M H : ℕ} (hp_dvd : p ∣ M / p) (hmul : M / p * p = M)
    (hdiv_prev : M / p ∣ 2 ^ H - 1) (hndiv_curr : ¬M ∣ 2 ^ H - 1)
    {z : K} (hz : orderOf z = M) :
    ∑ t ∈ Finset.range p, z ^ (2 ^ (H * t)) = 0 := by
  let ω : K := z ^ (2 ^ H - 1)
  have hpos : 1 ≤ 2 ^ H := one_le_pow₀ (by decide)
  have hz_pow : z ^ M = 1 := hz ▸ pow_orderOf_eq_one z
  have hz_step : z ^ (2 ^ H) = z * ω := by
    dsimp [ω]
    rw [← pow_succ', Nat.sub_add_cancel hpos]
  have hω_pow_p : ω ^ p = 1 := by
    obtain ⟨d, hd⟩ := hdiv_prev
    have hmul_exp : (2 ^ H - 1) * p = M * d := by
      calc
        (2 ^ H - 1) * p = M / p * d * p := by rw [hd]
        _ = M / p * p * d := by ring
        _ = M * d := by rw [hmul]
    dsimp [ω]
    rw [← pow_mul, hmul_exp, pow_mul, hz_pow, one_pow]
  have hω_ne_one : ω ≠ 1 := fun h1 =>
    hndiv_curr (hz ▸ (orderOf_dvd_iff_pow_eq_one).mpr h1)
  have hω_fix : ω ^ (2 ^ H) = ω := by
    obtain ⟨d, hd⟩ := hp_dvd.trans hdiv_prev
    have h1 : ω ^ (2 ^ H - 1) = 1 := by rw [hd, pow_mul, hω_pow_p, one_pow]
    calc
      ω ^ (2 ^ H) = ω ^ (2 ^ H - 1) * ω := by
        rw [← pow_succ, Nat.sub_add_cancel hpos]
      _ = ω := by rw [h1, one_mul]
  have hiter (t : ℕ) : z ^ (2 ^ (H * t)) = z * ω ^ t := by
    induction t with
    | zero => simp
    | succ t ih =>
        rw [Nat.mul_succ, pow_add, pow_mul, ih, mul_pow, hz_step,
          ← pow_mul, pow_mul', hω_fix]
        ring
  have hgeom : ∑ t ∈ Finset.range p, ω ^ t = 0 := by
    have hmul_geom := geom_sum_mul ω p
    rw [hω_pow_p, sub_self] at hmul_geom
    exact (mul_eq_zero.mp hmul_geom).resolve_right (sub_ne_zero.mpr hω_ne_one)
  calc
    ∑ t ∈ Finset.range p, z ^ (2 ^ (H * t)) =
        ∑ t ∈ Finset.range p, z * ω ^ t :=
      Finset.sum_congr rfl (fun t _ => hiter t)
    _ = z * ∑ t ∈ Finset.range p, ω ^ t := (Finset.mul_sum _ _ _).symm
    _ = 0 := by rw [hgeom, mul_zero]

theorem orderOf_inv_field {K : Type*} [Field K] (z : K) :
    orderOf z⁻¹ = orderOf z := by
  apply Nat.dvd_antisymm
  · rw [orderOf_dvd_iff_pow_eq_one, inv_pow, pow_orderOf_eq_one, inv_one]
  · have h : (z⁻¹) ^ orderOf z⁻¹ = 1 := pow_orderOf_eq_one z⁻¹
    rw [inv_pow, inv_eq_one] at h
    exact (orderOf_dvd_iff_pow_eq_one).mpr h

/-- General five-term Frobenius-step obstruction in characteristic two:
no relation `(ζ + ζ⁻¹) + 1 = η + η⁻¹` can hold when `ζ` and `η` have orders
`M` and `L` whose `p`-quotients divide `2^H - 1` while `M` and `L` do not. -/
theorem not_five_term_of_frobenius_step {K : Type*} [Field K] [CharP K 2]
    {p M L H : ℕ} (hp_odd : Odd p)
    (hpM : p ∣ M / p) (hMmul : M / p * p = M)
    (hdivM : M / p ∣ 2 ^ H - 1) (hndivM : ¬M ∣ 2 ^ H - 1)
    (hpL : p ∣ L / p) (hLmul : L / p * p = L)
    (hdivL : L / p ∣ 2 ^ H - 1) (hndivL : ¬L ∣ 2 ^ H - 1)
    {ζ η : K} (hζ : orderOf ζ = M) (hη : orderOf η = L)
    (hrel : (ζ + ζ⁻¹) + 1 = η + η⁻¹) : False := by
  have hsum_zero : (1 : K) + ζ + ζ⁻¹ + η + η⁻¹ = 0 := by
    calc
      (1 : K) + ζ + ζ⁻¹ + η + η⁻¹ =
          ((ζ + ζ⁻¹) + 1) + (η + η⁻¹) := by ring
      _ = (η + η⁻¹) + (η + η⁻¹) := by rw [hrel]
      _ = 0 := CharTwo.add_self_eq_zero _
  have hpow_step (t : ℕ) :
      (1 : K) + ζ ^ (2 ^ (H * t)) + (ζ⁻¹) ^ (2 ^ (H * t)) +
        η ^ (2 ^ (H * t)) + (η⁻¹) ^ (2 ^ (H * t)) = 0 := by
    have hpow := congrArg (fun x : K => x ^ (2 ^ (H * t))) hsum_zero
    have h0 : (0 : K) ^ (2 ^ (H * t)) = 0 :=
      zero_pow (pow_ne_zero (H * t) (by decide))
    simpa only [add_pow_char_pow, one_pow, h0] using hpow
  have hsum_all :
      ∑ t ∈ Finset.range p,
        ((1 : K) + ζ ^ (2 ^ (H * t)) + (ζ⁻¹) ^ (2 ^ (H * t)) +
          η ^ (2 ^ (H * t)) + (η⁻¹) ^ (2 ^ (H * t))) = 0 :=
    Finset.sum_eq_zero (fun t _ => hpow_step t)
  simp only [Finset.sum_add_distrib] at hsum_all
  rw [sum_frobenius_step_eq_zero_general hpM hMmul hdivM hndivM hζ,
    sum_frobenius_step_eq_zero_general hpM hMmul hdivM hndivM
      ((orderOf_inv_field ζ).trans hζ),
    sum_frobenius_step_eq_zero_general hpL hLmul hdivL hndivL hη,
    sum_frobenius_step_eq_zero_general hpL hLmul hdivL hndivL
      ((orderOf_inv_field η).trans hη)] at hsum_all
  simp only [add_zero, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    mul_one] at hsum_all
  obtain ⟨m, rfl⟩ := hp_odd
  have hp_one : ((2 * m + 1 : ℕ) : K) = 1 := by
    push_cast
    simp [CharTwo.two_eq_zero]
  exact one_ne_zero (hp_one ▸ hsum_all)

/-- No five-term relation `1 + ζ + ζ⁻¹ + η + η⁻¹ = 0` can hold in
characteristic two when both `ζ` and `η` have exact order `p^j` above the
Wieferich plateau `c`. -/
private theorem not_five_term_above_plateau {K : Type*} [Field K] [CharP K 2]
    {p j : ℕ} (hp : p.Prime) (hodd : Odd p)
    (hj : padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) < j)
    {ζ η : K} (hζ : orderOf ζ = p ^ j) (hη : orderOf η = p ^ j)
    (hrel : (ζ + ζ⁻¹) + 1 = η + η⁻¹) : False := by
  let h := orderOf (2 : ZMod p)
  let c := padicValNat p (2 ^ h - 1)
  change c < j at hj
  have hh_pos : 0 < h := two_order_pos hp hodd
  have hc_pos : 1 ≤ c := one_le_padicValNat_two_pow_orderOf hp hodd
  have hj2 : 2 ≤ j := by omega
  let H := orderOf (2 : ZMod (p ^ (j - 1)))
  have hdiv_prev : p ^ (j - 1) ∣ 2 ^ H - 1 :=
    (zmod_two_pow_eq_one_iff (p ^ (j - 1)) H).mp (pow_orderOf_eq_one _)
  have hord_prev : H = h * p ^ (j - 1 - c) :=
    orderOf_two_mod_prime_pow hp hodd (by omega)
  have hord_curr : orderOf (2 : ZMod (p ^ j)) = H * p := by
    have hcur := orderOf_two_mod_prime_pow hp hodd (by omega : 0 < j)
    change orderOf (2 : ZMod (p ^ j)) = h * p ^ (j - c) at hcur
    rw [hcur, hord_prev, mul_assoc, ← pow_succ,
      show j - 1 - c + 1 = j - c by omega]
  have hH_pos : 0 < H := by
    rw [hord_prev]
    exact mul_pos hh_pos (pow_pos hp.pos _)
  have hndiv_curr : ¬p ^ j ∣ 2 ^ H - 1 := by
    rw [← zmod_two_pow_eq_one_iff, ← orderOf_dvd_iff_pow_eq_one, hord_curr]
    intro hdvd
    have hle := Nat.le_of_dvd hH_pos hdvd
    have hgt : 1 < p := hp.one_lt
    nlinarith
  have hmul : p ^ (j - 1) * p = p ^ j := by
    rw [← pow_succ, show j - 1 + 1 = j by omega]
  have hdiv : p ^ j / p = p ^ (j - 1) := by
    rw [← hmul, Nat.mul_div_cancel _ hp.pos]
  have hp_dvd : p ∣ p ^ j / p := by
    rw [hdiv]
    exact dvd_pow_self p (by omega : j - 1 ≠ 0)
  rw [← hdiv] at hdiv_prev hmul
  exact not_five_term_of_frobenius_step hodd hp_dvd hmul hdiv_prev hndiv_curr
    hp_dvd hmul hdiv_prev hndiv_curr hζ hη hrel

theorem adjoin_add_one_eq {K : Type*} [Field K] [CharP K 2]
    [Algebra (ZMod 2) K] (a : K) :
    IntermediateField.adjoin (ZMod 2) ({a + 1} : Set K) =
      IntermediateField.adjoin (ZMod 2) ({a} : Set K) := by
  apply le_antisymm
  · rw [IntermediateField.adjoin_le_iff]
    intro x hx
    rw [Set.mem_singleton_iff.mp hx]
    exact add_mem (IntermediateField.mem_adjoin_simple_self (ZMod 2) a)
      (one_mem _)
  · rw [IntermediateField.adjoin_le_iff]
    intro x hx
    rw [Set.mem_singleton_iff.mp hx]
    have ha : (a + 1) + 1 = a := by
      calc
        (a + 1) + 1 = a + (1 + 1) := by ring
        _ = a := by rw [CharTwo.add_self_eq_zero, add_zero]
    have hmem : (a + 1) + 1 ∈
        IntermediateField.adjoin (ZMod 2) ({a + 1} : Set K) :=
      add_mem (IntermediateField.mem_adjoin_simple_self (ZMod 2) (a + 1))
        (one_mem _)
    rwa [ha] at hmem

/-- Common-root extraction for odd index `N`: any common root `a` of `fib N`
and `fib N (X + 1)` over an algebraically closed characteristic-two field
yields nontrivial `N`-th roots of unity `ζ, η` with `a = ζ + ζ⁻¹`,
`a + 1 = η + η⁻¹`, and equal signed orders `ρ₂(ord(ζ)) = ρ₂(ord(η))`. -/
theorem exists_roots_of_common_fib_root {K : Type*} [Field K] [IsAlgClosed K]
    [CharP K 2] [Algebra (ZMod 2) K] {N : ℕ} (hN : Odd N) (a : K)
    (ha1 : eval₂ (ZMod.castHom (dvd_refl 2) K) a (fib N) = 0)
    (ha2 : eval₂ (ZMod.castHom (dvd_refl 2) K) (a + 1) (fib N) = 0) :
    ∃ (ζ η : K) (hM_odd : Odd (orderOf ζ)) (hL_odd : Odd (orderOf η)),
      1 < orderOf ζ ∧ 1 < orderOf η ∧
      orderOf ζ ∣ N ∧ orderOf η ∣ N ∧
      a = ζ + ζ⁻¹ ∧ a + 1 = η + η⁻¹ ∧
      signedOrder 2 (orderOf ζ) (Nat.coprime_two_left.mpr hM_odd) =
        signedOrder 2 (orderOf η) (Nat.coprime_two_left.mpr hL_odd) := by
  obtain ⟨ζ, hζ1, hζpow, haζ⟩ := (eval₂_fib_eq_zero_iff_of_odd hN a).mp ha1
  obtain ⟨η, hη1, hηpow, haη⟩ := (eval₂_fib_eq_zero_iff_of_odd hN (a + 1)).mp ha2
  have hM_dvd : orderOf ζ ∣ N := (orderOf_dvd_iff_pow_eq_one).mpr hζpow
  have hL_dvd : orderOf η ∣ N := (orderOf_dvd_iff_pow_eq_one).mpr hηpow
  have hM_pos : 0 < orderOf ζ := Nat.pos_of_dvd_of_pos hM_dvd hN.pos
  have hL_pos : 0 < orderOf η := Nat.pos_of_dvd_of_pos hL_dvd hN.pos
  have hM_gt : 1 < orderOf ζ := by
    by_contra hle
    exact hζ1 (orderOf_eq_one_iff.mp (by omega))
  have hL_gt : 1 < orderOf η := by
    by_contra hle
    exact hη1 (orderOf_eq_one_iff.mp (by omega))
  have hM_odd : Odd (orderOf ζ) := Odd.of_dvd_nat hN hM_dvd
  have hL_odd : Odd (orderOf η) := Odd.of_dvd_nat hN hL_dvd
  have hdegζ := finrank_adjoin_add_inv_eq_signedOrder hM_gt hM_odd rfl
  have hdegη := finrank_adjoin_add_inv_eq_signedOrder hL_gt hL_odd rfl
  rw [← haζ] at hdegζ
  rw [← haη, adjoin_add_one_eq a] at hdegη
  exact ⟨ζ, η, hM_odd, hL_odd, hM_gt, hL_gt, hM_dvd, hL_dvd, haζ, haη,
    hdegζ.symm.trans hdegη⟩

/-- Every common root of `fib (p^k)` and `(fib (p^k)).comp (X + 1)` in an
algebraically closed field of characteristic two is already a common root
at index `p^c`. -/
theorem common_root_fib_prime_pow_imp_plateau {K : Type*}
    [Field K] [IsAlgClosed K] [CharP K 2] [Algebra (ZMod 2) K]
    {p k : ℕ} (hp : p.Prime) (hodd : Odd p)
    (a : K)
    (ha1 : eval₂ (ZMod.castHom (dvd_refl 2) K) a (fib (p ^ k)) = 0)
    (ha2 : eval₂ (ZMod.castHom (dvd_refl 2) K) (a + 1) (fib (p ^ k)) = 0) :
    let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
    eval₂ (ZMod.castHom (dvd_refl 2) K) a (fib (p ^ c)) = 0 ∧
      eval₂ (ZMod.castHom (dvd_refl 2) K) (a + 1) (fib (p ^ c)) = 0 := by
  intro c
  obtain ⟨ζ, η, hM_odd, hL_odd, hM_gt, hL_gt, hM_dvd, hL_dvd,
    haζ, haη, hsigned_eq⟩ :=
    exists_roots_of_common_fib_root (Odd.pow hodd) a ha1 ha2
  obtain ⟨j, _, hζord⟩ := (Nat.dvd_prime_pow hp).mp hM_dvd
  obtain ⟨ℓ, _, hηord⟩ := (Nat.dvd_prime_pow hp).mp hL_dvd
  have hj_pos : 0 < j := by
    by_contra hj0
    rw [show j = 0 by omega, pow_zero] at hζord
    omega
  have hℓ_pos : 0 < ℓ := by
    by_contra hℓ0
    rw [show ℓ = 0 by omega, pow_zero] at hηord
    omega
  rw [signedOrder_two_congr hζord _ (two_coprime_odd_pow hodd j),
    signedOrder_two_congr hηord _ (two_coprime_odd_pow hodd ℓ),
    signedOrder_two_prime_pow_eq hp hodd hj_pos,
    signedOrder_two_prime_pow_eq hp hodd hℓ_pos] at hsigned_eq
  have hρ_pos : 0 < signedOrder 2 p (Nat.coprime_two_left.mpr hodd) :=
    (signedOrder_spec 2 p (Nat.coprime_two_left.mpr hodd)).1
  have hpow_eq : p ^ (j - c) = p ^ (ℓ - c) :=
    Nat.eq_of_mul_eq_mul_left hρ_pos hsigned_eq
  have hsub_eq : j - c = ℓ - c :=
    Nat.pow_right_injective hp.two_le hpow_eq
  have hjc : j ≤ c ∧ ℓ ≤ c := by
    by_contra hnot
    have hgt : c < j ∧ j = ℓ := by omega
    rcases hgt with ⟨hcj, rfl⟩
    exact not_five_term_above_plateau hp hodd hcj hζord hηord
      (by rw [← haζ, ← haη])
  have hζ1 : ζ ≠ 1 := fun h1 => by rw [orderOf_eq_one_iff.mpr h1] at hM_gt; omega
  have hη1 : η ≠ 1 := fun h1 => by rw [orderOf_eq_one_iff.mpr h1] at hL_gt; omega
  have hζc : ζ ^ (p ^ c) = 1 := by
    rw [← orderOf_dvd_iff_pow_eq_one, hζord]
    exact pow_dvd_pow p hjc.1
  have hηc : η ^ (p ^ c) = 1 := by
    rw [← orderOf_dvd_iff_pow_eq_one, hηord]
    exact pow_dvd_pow p hjc.2
  exact ⟨(eval₂_fib_eq_zero_iff (p ^ c) a).mpr
      (Or.inr ⟨ζ, hζ1, hζc, haζ⟩),
    (eval₂_fib_eq_zero_iff (p ^ c) (a + 1)).mpr
      (Or.inr ⟨η, hη1, hηc, haη⟩)⟩

theorem eval₂_gcd_eq_zero {K : Type*} [Field K]
    (f : ZMod 2 →+* K) (a : K) {P Q : (ZMod 2)[X]}
    (hP : eval₂ f a P = 0) (hQ : eval₂ f a Q = 0) :
    eval₂ f a (gcd P Q) = 0 := by
  have hd : EuclideanDomain.gcd P Q ∣ gcd P Q :=
    dvd_gcd (EuclideanDomain.gcd_dvd_left P Q) (EuclideanDomain.gcd_dvd_right P Q)
  have hraw : eval₂ f a (EuclideanDomain.gcd P Q) = 0 :=
    Polynomial.eval₂_gcd_eq_zero hP hQ
  exact eval₂_eq_zero_of_dvd_of_eval₂_eq_zero f a hd hraw

/-- If `B` is square-free over `ZMod 2` and every root of `B` in
`AlgebraicClosure (ZMod 2)` is a root of `A`, then `B ∣ A`. -/
theorem dvd_of_squarefree_of_root_imp {A B : (ZMod 2)[X]}
    (hB : Squarefree B)
    (hroots : ∀ a : AlgebraicClosure (ZMod 2),
      eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) a B = 0 →
        eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) a A = 0) :
    B ∣ A := by
  let K := AlgebraicClosure (ZMod 2)
  let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
  let g := gcd B A
  let q := B / g
  have hB0 : B ≠ 0 := hB.ne_zero
  have hg0 : g ≠ 0 := fun h => hB0 ((gcd_eq_zero_iff B A).mp h).1
  have hmul : g * q = B :=
    EuclideanDomain.mul_div_cancel' hg0 (gcd_dvd_left B A)
  have hcop : IsCoprime g q := by
    have hd_unit : IsUnit (gcd g q) := by
      apply hB (gcd g q)
      rw [← hmul]
      exact mul_dvd_mul (gcd_dvd_left g q) (gcd_dvd_right g q)
    exact isCoprime_of_dvd _ _ (fun hu => hg0 (hu.1)) fun p hp _ hpg hpq =>
      hp (isUnit_of_dvd_unit (dvd_gcd hpg hpq) hd_unit)
  by_cases hq1 : q = 1
  · have hBg : B = g := by rw [← hmul, hq1, mul_one]
    rw [hBg]
    exact gcd_dvd_right B A
  · exfalso
    have hq_not_unit : ¬IsUnit q := by
      intro hu
      apply hq1
      calc
        q = normalize q := (normalize_f2_poly q).symm
        _ = 1 := normalize_eq_one.mpr hu
    have hq_deg : q.degree ≠ 0 :=
      fun hdeg => hq_not_unit (Polynomial.isUnit_iff_degree_eq_zero.mpr hdeg)
    have hmap_deg : (q.map f).degree ≠ 0 := by
      rwa [Polynomial.degree_map_eq_of_injective f.injective]
    obtain ⟨a, ha⟩ := IsAlgClosed.exists_root (q.map f) hmap_deg
    have ha_q : eval₂ f a q = 0 := by
      rwa [Polynomial.IsRoot.def, Polynomial.eval_map] at ha
    have ha_B : eval₂ f a B = 0 := by
      rw [← hmul, eval₂_mul, ha_q, mul_zero]
    have ha_A : eval₂ f a A = 0 := hroots a ha_B
    have ha_g : eval₂ f a g = 0 := eval₂_gcd_eq_zero f a ha_B ha_A
    obtain ⟨u, v, huv⟩ := hcop
    have heval := congrArg (eval₂ f a) huv
    simp only [eval₂_add, eval₂_mul, eval₂_one, ha_g, ha_q, mul_zero,
      add_zero] at heval
    exact zero_ne_one heval

/-- General polynomial-gcd degree equality for odd indices `M ∣ N` when every
common root of `fib N` and `(fib N).comp (X + 1)` in `AlgebraicClosure (ZMod 2)`
is already a common root at index `M`. -/
theorem gcdDegree_eq_of_dvd_of_common_root_imp {M N : ℕ}
    (hM_odd : Odd M) (hN_odd : Odd N) (hdvd : M ∣ N)
    (hroots : ∀ a : AlgebraicClosure (ZMod 2),
      eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) a
          (fib N) = 0 →
        eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) (a + 1)
          (fib N) = 0 →
        eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) a
            (fib M) = 0 ∧
          eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) (a + 1)
            (fib M) = 0) :
    gcdDegree (N - 1) (N - 1) = gcdDegree (M - 1) (M - 1) := by
  have hN_succ : N - 1 + 1 = N := Nat.sub_add_cancel hN_odd.pos
  have hM_succ : M - 1 + 1 = M := Nat.sub_add_cancel hM_odd.pos
  have hle : gcdDegree (M - 1) (M - 1) ≤ gcdDegree (N - 1) (N - 1) := by
    apply gcdDegree_mono_of_dvd <;> rw [hM_succ, hN_succ] <;> exact hdvd
  apply le_antisymm _ hle
  obtain ⟨rN, hrN⟩ := hN_odd
  obtain ⟨rM, hrM⟩ := hM_odd
  let RN := fib (rN + 1) + fib rN
  let RM := fib (rM + 1) + fib rM
  let GN := gcd RN (RN.comp (X + 1))
  let GM := gcd RM (RM.comp (X + 1))
  have hfib_N : fib N = RN ^ 2 := by rw [hrN]; exact fib_odd_square rN
  have hfib_M : fib M = RM ^ 2 := by rw [hrM]; exact fib_odd_square rM
  have hgcd_N : gcd (fib N) ((fib N).comp (X + 1)) = GN ^ 2 := by
    rw [hfib_N, pow_comp, gcd_sq_f2_polynomial]
  have hgcd_M : gcd (fib M) ((fib M).comp (X + 1)) = GM ^ 2 := by
    rw [hfib_M, pow_comp, gcd_sq_f2_polynomial]
  have hGN_sq : Squarefree GN :=
    Squarefree.gcd_left _ (fib_odd_square_root_squarefree rN)
  have hGM0 : GM ^ 2 ≠ 0 := by
    rw [← hgcd_M]
    intro hg
    have h0 := ((gcd_eq_zero_iff _ _).mp hg).1
    rw [← hM_succ] at h0
    exact fib_succ_ne_zero (M - 1) h0
  have hdvd_G : GN ∣ GM := by
    apply dvd_of_squarefree_of_root_imp hGN_sq
    intro a ha
    let f : ZMod 2 →+* AlgebraicClosure (ZMod 2) :=
      ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))
    have ha_sq : eval₂ f a (GN ^ 2) = 0 := by
      rw [pow_two, eval₂_mul, ha, zero_mul]
    have ha_fib_N : eval₂ f a (fib N) = 0 := by
      obtain ⟨q, hq⟩ :=
        hgcd_N ▸ gcd_dvd_left (fib N) ((fib N).comp (X + 1))
      rw [hq, eval₂_mul, ha_sq, zero_mul]
    have ha_shift_N : eval₂ f (a + 1) (fib N) = 0 := by
      obtain ⟨q, hq⟩ :=
        hgcd_N ▸ gcd_dvd_right (fib N) ((fib N).comp (X + 1))
      have hcomp : eval₂ f a ((fib N).comp (X + 1)) = 0 := by
        rw [hq, eval₂_mul, ha_sq, zero_mul]
      simpa [eval₂_comp] using hcomp
    obtain ⟨ha_fib_M, ha_shift_M⟩ := hroots a ha_fib_N ha_shift_N
    have hshift_eval_M : eval₂ f a ((fib M).comp (X + 1)) = 0 := by
      simpa [eval₂_comp] using ha_shift_M
    have ha_GM_sq : eval₂ f a (GM ^ 2) = 0 := by
      rw [← hgcd_M]
      exact eval₂_gcd_eq_zero f a ha_fib_M hshift_eval_M
    rw [pow_two, eval₂_mul] at ha_GM_sq
    exact (mul_eq_zero.mp ha_GM_sq).elim id id
  unfold gcdDegree
  rw [hN_succ, hM_succ, hgcd_N, hgcd_M]
  exact Polynomial.natDegree_le_of_dvd (pow_dvd_pow_of_dvd hdvd_G 2) hGM0

/-- Polynomial form of Theorem 4.12: for an odd prime `p` and `k ≥ c`,
the square-grid Fibonacci gcd at `p^k` equals that at `p^c`. -/
theorem gcdDegree_prime_pow_eq_plateau {p k : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hk : padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ≤ k) :
    let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
    gcdDegree (p ^ k - 1) (p ^ k - 1) =
      gcdDegree (p ^ c - 1) (p ^ c - 1) :=
  gcdDegree_eq_of_dvd_of_common_root_imp (Odd.pow hodd) (Odd.pow hodd)
    (pow_dvd_pow p hk) (common_root_fib_prime_pow_imp_plateau hp hodd)

/-- Theorem 4.12 (`primePowerStabilization`) of `finite_fields.tex`:
for an odd prime `p` and `c = v_p(2^(ord_p(2)) - 1)`,
`d(p^k - 1) = d(p^c - 1)` for every `k ≥ c`. -/
theorem nullitySquare_prime_pow_eq_plateau {p k : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hk : padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ≤ k) :
    let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
    nullitySquare (p ^ k - 1) = nullitySquare (p ^ c - 1) := by
  intro c
  rw [nullitySquare_eq_fibonacci_gcd_degree,
    nullitySquare_eq_fibonacci_gcd_degree]
  exact gcdDegree_prime_pow_eq_plateau hp hodd hk

/-- Corollary 4.13 (`pk-1Equalsp-1`) of `finite_fields.tex`:
for a non-Wieferich prime `p` and `k ≥ 1`, `d(p^k - 1) = d(p - 1)`. -/
theorem nullitySquare_prime_pow_eq_of_not_wieferich {p k : ℕ}
    (hp : p.Prime) (hnot : ¬IsWieferichPrime p) (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  by_cases hp2 : p = 2
  · subst p
    have hrec_k := nullitySquare_two_adic 1 k odd_one
    have hrec_1 := nullitySquare_two_adic 1 1 odd_one
    simp only [mul_one, Nat.sub_self, nullitySquare_zero, mul_zero, zero_add,
      show ¬(3 ∣ 1) by decide, ite_false] at hrec_k hrec_1
    simpa using hrec_k.trans hrec_1.symm
  · have hodd : Odd p := hp.odd_of_ne_two hp2
    have hc1 := padicValNat_two_pow_orderOf_eq_one_of_not_wieferich hp hodd hnot
    have hstab :
        nullitySquare (p ^ k - 1) =
          nullitySquare
            (p ^ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1) :=
      nullitySquare_prime_pow_eq_plateau hp hodd (by omega)
    rw [hc1, pow_one] at hstab
    exact hstab

/-- In an algebraically closed field, an element of order `p^j` with `j > 0`
has iterated `p`-th roots of every order `p^(j + m)`. -/
theorem exists_orderOf_eq_prime_pow_add {K : Type*} [Field K] [IsAlgClosed K]
    {p j : ℕ} (hp : p.Prime) (hj : 0 < j) {z : K} (hz : orderOf z = p ^ j) (m : ℕ) :
    ∃ w : K, orderOf w = p ^ (j + m) := by
  have : Fact p.Prime := ⟨hp⟩
  induction m with
  | zero => exact ⟨z, hz⟩
  | succ m ih =>
    obtain ⟨w, hw⟩ := ih
    obtain ⟨y, hy⟩ := IsAlgClosed.exists_pow_nat_eq w hp.pos
    refine ⟨y, ?_⟩
    rw [← add_assoc]
    apply orderOf_eq_prime_pow
    · obtain ⟨s, hs⟩ : ∃ s, j + m = s + 1 := ⟨j + m - 1, by omega⟩
      rw [hs, pow_succ', pow_mul, hy]
      intro h
      have hdvd : p ^ (s + 1) ∣ p ^ s := by
        rw [← hs, ← hw]
        exact orderOf_dvd_of_pow_eq_one h
      have := (Nat.pow_dvd_pow_iff_le_right hp.one_lt).mp hdvd
      omega
    · rw [pow_succ', pow_mul, hy, ← hw, pow_orderOf_eq_one]

/-- The trace of a primitive generator is a root of
`X * fib a + 1 + X * fib b`. Its degree gives a lower bound on the larger
exponent in *any* choice of generator. -/
theorem signedOrder_le_max_of_five_term_powers {K : Type*} [Field K] [CharP K 2]
    {N : ℕ} (hN : 1 < N) (ho : Odd N) {u : K} (hu : orderOf u = N) (a b : ℕ)
    (h : reciprocalSum (u ^ a) + 1 = reciprocalSum (u ^ b)) :
    signedOrder 2 N (Nat.coprime_two_left.mpr ho) ≤ max a b := by
  let := ZMod.algebra K 2
  have hu0 := (IsPrimitiveRoot.iff_orderOf.mpr hu).ne_zero (by omega)
  let P := X * fib a + 1 + X * fib b
  have hP : P ≠ 0 := by
    intro hz
    have := congrArg (eval (0 : ZMod 2)) hz
    simp [P] at this
  have hb (n : ℕ) : (X * fib n).natDegree ≤ n := by
    cases n with
    | zero => simp
    | succ n =>
      rw [natDegree_X_mul (fib_succ_ne_zero n), (fib_succ_isMonicOfDegree n).natDegree_eq]
  have hd : P.natDegree ≤ max a b :=
    (natDegree_add_le _ _).trans (max_le_max (by simpa using hb a) (hb b))
  have hroot : aeval (u + u⁻¹) P = 0 := by
    change eval₂ (ZMod.castHom (dvd_refl 2) K) (u + u⁻¹) (X * fib a + 1 + X * fib b) = 0
    rw [eval₂_add, eval₂_add, eval₂_one, eval₂_mul, eval₂_mul, eval₂_X,
      mul_eval₂_fib_eq_pow_add_inv_pow u hu0, mul_eval₂_fib_eq_pow_add_inv_pow u hu0,
      CharTwo.add_eq_zero, inv_pow, inv_pow]
    exact h
  have hdeg := natDegree_le_of_dvd (minpoly.dvd (ZMod 2) _ hroot) hP
  rw [← IntermediateField.adjoin.finrank (isIntegral_add_inv_of_orderOf u (by omega) hu),
    finrank_adjoin_add_inv_eq_signedOrder hN ho hu] at hdeg
  exact hdeg.trans hd

/-- With the first coordinate primitive, inversion of the second lets us take
its exponent in the lower half of the residue interval. -/
theorem exists_normalized_five_term_slope {K : Type*} [Field K] [CharP K 2]
    {N : ℕ} (hN : 3 < N) (ho : Odd N) {u v : K} (hu : orderOf u = N) (hv : v ^ N = 1)
    (hrel : (u + u⁻¹) + 1 = v + v⁻¹) :
    ∃ s : ℕ, signedOrder 2 N (Nat.coprime_two_left.mpr ho) ≤ s ∧ 2 * s < N ∧
      (1 : K) + u + u⁻¹ + u ^ s + (u ^ s)⁻¹ = 0 := by
  have : NeZero N := ⟨by omega⟩
  have hprim : IsPrimitiveRoot u N := IsPrimitiveRoot.iff_orderOf.mpr hu
  obtain ⟨t, ht, rfl⟩ := hprim.eq_pow_of_pow_eq_one hv
  obtain ⟨s, hs, he⟩ : ∃ s : ℕ, 2 * s < N ∧ (u + u⁻¹) + 1 = u ^ s + (u ^ s)⁻¹ := by
    by_cases h : 2 * t < N
    · exact ⟨t, h, hrel⟩
    have hsub : u ^ (N - t) = (u ^ t)⁻¹ :=
      eq_inv_of_mul_eq_one_left ((pow_sub_mul_pow u ht.le).trans hprim.pow_eq_one)
    exact ⟨N - t, by obtain ⟨m, hm⟩ := ho; omega, by rw [hsub, inv_inv, add_comm _ (u ^ t), hrel]⟩
  refine ⟨s, ?_, hs, by linear_combination CharTwo.add_eq_zero.mpr he⟩
  have hs0 : s ≠ 0 := by
    rintro rfl
    rw [pow_zero, inv_one, CharTwo.add_self_eq_zero] at he
    have h3 := orderOf_eq_three_of_reciprocalSum_eq_one (u := u) (CharTwo.add_eq_zero.mp he)
    omega
  simpa only [max_eq_right (by omega : 1 ≤ s)] using
    signedOrder_le_max_of_five_term_powers (by omega : 1 < N) ho hu 1 s (by rw [pow_one]; exact he)

/-- Descending a `p^c`-th root to a `p`-th root is exactly the divisibility
condition on its exponent, including negative exponents. -/
theorem zpow_pow_prime_eq_one_iff {K : Type*} [Field K] {p c : ℕ}
    (hp : p.Prime) (hc : 1 ≤ c) {θ : K} (hθ : orderOf θ = p ^ c) (n : ℤ) :
    (θ ^ n) ^ p = 1 ↔ ((p ^ (c - 1) : ℕ) : ℤ) ∣ n := by
  let u := Units.mk0 θ ((IsPrimitiveRoot.iff_orderOf.mpr hθ).ne_zero (pow_ne_zero _ hp.ne_zero))
  have hu : orderOf u = p ^ c := by rw [← orderOf_units]; exact hθ
  have hpow : (θ ^ n) ^ p = 1 ↔ u ^ (n * p) = 1 := by
    rw [← Units.val_inj, Units.val_zpow_eq_zpow_val, zpow_mul, zpow_natCast]
    rfl
  rw [hpow, ← orderOf_dvd_iff_zpow_eq_one, hu,
    show p ^ c = p ^ (c - 1) * p by rw [← pow_succ, Nat.sub_add_cancel hc], Nat.cast_mul,
    mul_dvd_mul_iff_right (by exact_mod_cast hp.ne_zero : (p : ℤ) ≠ 0)]

/-- Endpoint equivalence, (2) ⇒ (1), of `five_term_plateau.tex`
(`thm:endpoint-equivalence`): let `p` be an odd prime and
`c = v_p(2^(ord_p(2)) - 1)`. If every relation
`1 + θ^a + θ^(-a) + θ^b + θ^(-b) = 0` in `𝔽̄₂` with `θ` of exact order `p^c`
has `p^(c - 1) ∣ a` and `p^(c - 1) ∣ b`, then `d(p^k - 1) = d(p - 1)` for
every `k ≥ 1`. -/
theorem nullitySquare_prime_pow_eq_of_five_term_endpoint {p k : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hend : ∀ θ : AlgebraicClosure (ZMod 2),
      orderOf θ = p ^ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) →
      ∀ a b : ℤ, 1 + θ ^ a + θ ^ (-a) + θ ^ b + θ ^ (-b) = 0 →
        ((p ^ (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1) : ℕ) : ℤ) ∣ a ∧
          ((p ^ (padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) - 1) : ℕ) : ℤ) ∣ b)
    (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  set c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
  have hc : 1 ≤ c := one_le_padicValNat_two_pow_orderOf hp hodd
  have hpc_ne : NeZero (p ^ c) := ⟨pow_ne_zero c hp.ne_zero⟩
  rw [nullitySquare_eq_fibonacci_gcd_degree, nullitySquare_eq_fibonacci_gcd_degree]
  refine gcdDegree_eq_of_dvd_of_common_root_imp hodd (Odd.pow hodd)
    (dvd_pow_self p (by omega)) fun x hx hx1 => ?_
  obtain ⟨hxc, hx1c⟩ :
      eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) x (fib (p ^ c)) = 0 ∧
        eval₂ (ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))) (x + 1)
          (fib (p ^ c)) = 0 :=
    common_root_fib_prime_pow_imp_plateau hp hodd x hx hx1
  obtain ⟨u, hu1, hu, hxu⟩ :=
    (eval₂_fib_eq_zero_iff_of_odd (Odd.pow hodd : Odd (p ^ c)) x).mp hxc
  obtain ⟨v, hv1, hv, hxv⟩ :=
    (eval₂_fib_eq_zero_iff_of_odd (Odd.pow hodd : Odd (p ^ c)) (x + 1)).mp hx1c
  -- Extend `u`, of order `p^e` with `0 < e ≤ c`, to an element `Θ` of order `p^c`.
  obtain ⟨e, he, hue⟩ := (Nat.dvd_prime_pow hp).mp (orderOf_dvd_of_pow_eq_one hu)
  have he_pos : 0 < e := by
    by_contra he0
    rw [show e = 0 by omega, pow_zero, orderOf_eq_one_iff] at hue
    exact hu1 hue
  obtain ⟨Θ, hΘord⟩ := exists_orderOf_eq_prime_pow_add hp he_pos hue (c - e)
  rw [Nat.add_sub_of_le he] at hΘord
  have hΘ : IsPrimitiveRoot Θ (p ^ c) := IsPrimitiveRoot.iff_orderOf.mpr hΘord
  have hdescend {i : ℕ} (hi : ((p ^ (c - 1) : ℕ) : ℤ) ∣ (i : ℤ)) : (Θ ^ i) ^ p = 1 := by
    simpa only [zpow_natCast] using (zpow_pow_prime_eq_one_iff hp hc hΘord i).mpr hi
  obtain ⟨i, -, rfl⟩ := hΘ.eq_pow_of_pow_eq_one hu
  obtain ⟨j, -, rfl⟩ := hΘ.eq_pow_of_pow_eq_one hv
  have hrel : (1 : AlgebraicClosure (ZMod 2)) + Θ ^ (i : ℤ) + Θ ^ (-(i : ℤ)) +
      Θ ^ (j : ℤ) + Θ ^ (-(j : ℤ)) = 0 := by
    simp only [zpow_neg, zpow_natCast]
    calc (1 : AlgebraicClosure (ZMod 2)) + Θ ^ i + (Θ ^ i)⁻¹ + Θ ^ j + (Θ ^ j)⁻¹
        = (x + 1) + (Θ ^ j + (Θ ^ j)⁻¹) := by rw [hxu]; ring
      _ = 0 := by rw [← hxv]; exact CharTwo.add_self_eq_zero (x + 1)
  obtain ⟨hi, hj⟩ := hend Θ hΘord i j hrel
  exact ⟨(eval₂_fib_eq_zero_iff_of_odd hodd x).mpr ⟨Θ ^ i, hu1, hdescend hi, hxu⟩,
    (eval₂_fib_eq_zero_iff_of_odd hodd (x + 1)).mpr ⟨Θ ^ j, hv1, hdescend hj, hxv⟩⟩

private theorem padicValNat_orderOf_eq_two_of_zmod_pow {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hsq : (2 : ZMod (p ^ 2)) ^ (p - 1) = 1)
    (hcube : (2 : ZMod (p ^ 3)) ^ (p - 1) ≠ 1) :
    padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) = 2 := by
  have hpgt : 1 < p := hp.one_lt
  have hne : 2 ^ (p - 1) - 1 ≠ 0 := by
    have : 1 < 2 ^ (p - 1) := Nat.one_lt_pow (by omega) (by decide)
    omega
  have hdvd2 : p ^ 2 ∣ 2 ^ (p - 1) - 1 :=
    (zmod_two_pow_eq_one_iff (p ^ 2) (p - 1)).mp hsq
  have hndvd3 : ¬p ^ 3 ∣ 2 ^ (p - 1) - 1 :=
    fun hd => hcube ((zmod_two_pow_eq_one_iff (p ^ 3) (p - 1)).mpr hd)
  have hge2 : 2 ≤ padicValNat p (2 ^ (p - 1) - 1) :=
    (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mp hdvd2
  have hlt3 : padicValNat p (2 ^ (p - 1) - 1) < 3 := by
    by_contra hge3
    exact hndvd3 ((padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mpr
      (by omega))
  rw [← padicValNat_two_pow_sub_one_eq_orderOf hp hodd]
  omega

/-- The stabilization exponent `c_1093 = v_1093(2^(ord_1093(2)) - 1)` is `2`. -/
theorem wieferich_depth_1093 :
    padicValNat 1093 (2 ^ orderOf (2 : ZMod 1093) - 1) = 2 := by
  apply padicValNat_orderOf_eq_two_of_zmod_pow (by norm_num : Nat.Prime 1093) (by decide)
  · have h1 : (2 : ZMod (1093 ^ 2)) ^ 13 = 8192 := by decide
    have h2 : (8192 : ZMod (1093 ^ 2)) ^ 7 = 823592 := by decide
    have h3 : (823592 : ZMod (1093 ^ 2)) ^ 12 = 1 := by decide
    have hexp : 1093 - 1 = 13 * 7 * 12 := by decide
    rw [hexp, pow_mul, pow_mul, h1, h2, h3]
  · have h1 : (2 : ZMod (1093 ^ 3)) ^ 13 = 8192 := by decide
    have h2 : (8192 : ZMod (1093 ^ 3)) ^ 7 = 1172774261 := by decide
    have h3 : (1172774261 : ZMod (1093 ^ 3)) ^ 12 = 581794064 := by decide
    have hexp : 1093 - 1 = 13 * 7 * 12 := by decide
    rw [hexp, pow_mul, pow_mul, h1, h2, h3]
    decide

/-- The stabilization exponent `c_3511 = v_3511(2^(ord_3511(2)) - 1)` is `2`. -/
theorem wieferich_depth_3511 :
    padicValNat 3511 (2 ^ orderOf (2 : ZMod 3511) - 1) = 2 := by
  apply padicValNat_orderOf_eq_two_of_zmod_pow (by norm_num : Nat.Prime 3511) (by decide)
  · have h1 : (2 : ZMod (3511 ^ 2)) ^ 13 = 8192 := by decide
    have h2 : (8192 : ZMod (3511 ^ 2)) ^ 15 = 1131557 := by decide
    have h3 : (1131557 : ZMod (3511 ^ 2)) ^ 18 = 1 := by decide
    have hexp : 3511 - 1 = 13 * 15 * 18 := by decide
    rw [hexp, pow_mul, pow_mul, h1, h2, h3]
  · have h1 : (2 : ZMod (3511 ^ 3)) ^ 13 = 8192 := by decide
    have h2 : (8192 : ZMod (3511 ^ 3)) ^ 15 = 30424466185 := by decide
    have h3 : (30424466185 : ZMod (3511 ^ 3)) ^ 18 = 628683172 := by decide
    have hexp : 3511 - 1 = 13 * 15 * 18 := by decide
    rw [hexp, pow_mul, pow_mul, h1, h2, h3]
    decide

/-- Combined form of Corollary 4.14 (`pk-1Equalsp-1Wieferich`):
for all `k ≥ 1`, `d(1093^k - 1) = 0 ∧ d(3511^k - 1) = 0`. -/
theorem nullitySquare_wieferich_1093_3511 (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (1093 ^ k - 1) = 0 ∧
      nullitySquare (3511 ^ k - 1) = 0 :=
  ⟨nullitySquare_1093_pow_sub_one k hk,
    nullitySquare_3511_pow_sub_one k hk⟩

/-- Prime-power stabilization `d(p^k - 1) = d(p - 1)` for every non-Wieferich
prime or `p ∈ {1093, 3511}`. -/
theorem nullitySquare_prime_pow_eq_of_not_wieferich_or_known {p k : ℕ}
    (hp : p.Prime)
    (hcase : ¬IsWieferichPrime p ∨ p = 1093 ∨ p = 3511)
    (hk : 1 ≤ k) :
    nullitySquare (p ^ k - 1) = nullitySquare (p - 1) := by
  rcases hcase with hnot | rfl | rfl
  · exact nullitySquare_prime_pow_eq_of_not_wieferich hp hnot hk
  · rw [nullitySquare_1093_pow_sub_one k hk, nullitySquare_1093_sub_one]
  · rw [nullitySquare_3511_pow_sub_one k hk, nullitySquare_3511_sub_one]

/-- Corollary 4.16 (`d2p-1`) of `finite_fields.tex`, conditional on
prime-power stabilization `d(p^m - 1) = d(p - 1)` for `m ≥ 1`:
for an odd prime `p` and `n, m ≥ 0`,
`d(2^n p^m - 1)` is `0` when `m = 0`, `2^(n + 1) - 2` when `m ≥ 1` and
`p = 3`, and `2^n d(p - 1)` when `m ≥ 1` and `p ≠ 3`. -/
theorem nullitySquare_two_pow_mul_prime_pow_of_stabilization {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hstab : ∀ m : ℕ, 1 ≤ m →
      nullitySquare (p ^ m - 1) = nullitySquare (p - 1))
    (n m : ℕ) :
    nullitySquare (2 ^ n * p ^ m - 1) =
      if m = 0 then 0
      else if p = 3 then 2 ^ (n + 1) - 2
      else 2 ^ n * nullitySquare (p - 1) := by
  have hrec := nullitySquare_two_adic (p ^ m) n (Odd.pow hodd)
  rw [hrec]
  by_cases hm : m = 0
  · subst m
    simp [nullitySquare_zero, show ¬(3 ∣ 1) by decide]
  · have hm1 : 1 ≤ m := Nat.pos_of_ne_zero hm
    rw [ite_eq_right hm, hstab m hm1]
    by_cases hp3 : p = 3
    · subst p
      have hdiv3 : 3 ∣ 3 ^ m := dvd_pow_self 3 hm
      have htwo : nullitySquare (3 - 1) = 0 :=
        GridFibonacci.nullitySquare_two_via_fibonacci
      simp only [↓reduceIte, ite_eq_left hdiv3, htwo, mul_zero, zero_add]
      have hpos : 0 < 2 ^ n := pow_pos (by decide : 0 < 2) n
      rw [pow_succ]
      omega
    · have hndiv3 : ¬3 ∣ p ^ m := by
        intro hdvd
        have h3p : 3 ∣ p := Nat.Prime.dvd_of_dvd_pow Nat.prime_three hdvd
        have heq : 3 = p :=
          (Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp h3p
        exact hp3 heq.symm
      simp [hp3, hndiv3]

/-- Corollary 4.16 (`d2p-1`) of `finite_fields.tex` for odd non-Wieferich
primes: for all `n, m ≥ 0`,
`d(2^n p^m - 1)` is `0` when `m = 0`, `2^(n + 1) - 2` when `m ≥ 1` and
`p = 3`, and `2^n d(p - 1)` when `m ≥ 1` and `p ≠ 3`. -/
theorem nullitySquare_two_pow_mul_prime_pow_of_not_wieferich {p : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hnot : ¬IsWieferichPrime p)
    (n m : ℕ) :
    nullitySquare (2 ^ n * p ^ m - 1) =
      if m = 0 then 0
      else if p = 3 then 2 ^ (n + 1) - 2
      else 2 ^ n * nullitySquare (p - 1) :=
  nullitySquare_two_pow_mul_prime_pow_of_stabilization hp hodd
    (fun _ hk => nullitySquare_prime_pow_eq_of_not_wieferich hp hnot hk) n m

/-- Corollary 4.16 (`d2p-1`) of `finite_fields.tex`:
for an odd prime `p` that is either non-Wieferich or one of the two known
Wieferich primes `1093` or `3511`, and for all `n, m ≥ 0`,
`d(2^n p^m - 1)` is `0` when `m = 0`, `2^(n + 1) - 2` when `m ≥ 1` and
`p = 3`, and `2^n d(p - 1)` when `m ≥ 1` and `p ≠ 3`. -/
theorem nullitySquare_two_pow_mul_prime_pow {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hcase : ¬IsWieferichPrime p ∨ p = 1093 ∨ p = 3511)
    (n m : ℕ) :
    nullitySquare (2 ^ n * p ^ m - 1) =
      if m = 0 then 0
      else if p = 3 then 2 ^ (n + 1) - 2
      else 2 ^ n * nullitySquare (p - 1) :=
  nullitySquare_two_pow_mul_prime_pow_of_stabilization hp hodd
    (fun _ hk =>
      nullitySquare_prime_pow_eq_of_not_wieferich_or_known hp hcase hk)
    n m

/-- Three is not a Wieferich prime (`2^2 - 1 = 3` is not divisible by `9`). -/
theorem not_isWieferichPrime_three : ¬IsWieferichPrime 3 := by
  rintro ⟨_, hdiv⟩
  exact (by decide : ¬(3 ^ 2 ∣ 2 ^ (3 - 1) - 1)) hdiv

/-- Special case `p = 3`, `n = 1` of Corollary 4.16: for every `m ≥ 1`,
`d(2 * 3^m - 1) = 2`, resolving Conjecture 5.1 of `nullity2.tex`. -/
theorem nullitySquare_two_mul_three_pow_sub_one (m : ℕ) (hm : 1 ≤ m) :
    nullitySquare (2 * 3 ^ m - 1) = 2 := by
  have h := nullitySquare_two_pow_mul_prime_pow_of_not_wieferich
    Nat.prime_three (by decide : Odd 3) not_isWieferichPrime_three 1 m
  have hm0 : m ≠ 0 := by omega
  simpa [hm0] using h

/-- The number of distinct signed powers of two modulo an odd `M > 1` is
twice the signed order `ρ_2(M)`. -/
theorem card_signedPowerResidues {M : ℕ} (hM : 1 < M)
    (hodd : Odd M) (hcop : (2 : ℕ).Coprime M) :
    (signedPowerResidues M hcop).card = 2 * signedOrder 2 M hcop := by
  have h := sum_signedPowerResidues hM hodd hcop (fun _ => (1 : ℕ))
  simpa [mul_comm] using h

/-- For an odd prime `p`, the signed powers of two exhaust `(ℤ/pℤ)ˣ` if and
only if `2 * ρ_2(p) = p - 1`. -/
theorem full_signedPowerResidues_iff_two_mul_signedOrder {p : ℕ}
    (hp : p.Prime) (hodd : Odd p) :
    (∀ u : (ZMod p)ˣ,
      u ∈ signedPowerResidues p (Nat.coprime_two_left.mpr hodd)) ↔
      2 * signedOrder 2 p (Nat.coprime_two_left.mpr hodd) = p - 1 := by
  have : NeZero p := ⟨hp.ne_zero⟩
  let hcop := Nat.coprime_two_left.mpr hodd
  have hcard_univ : (Finset.univ : Finset (ZMod p)ˣ).card = p - 1 := by
    rw [Finset.card_univ, ZMod.card_units_eq_totient, Nat.totient_prime hp]
  have hcard_sub :
      (signedPowerResidues p hcop).card = 2 * signedOrder 2 p hcop :=
    card_signedPowerResidues hp.one_lt hodd hcop
  constructor
  · intro hfull
    have heq : signedPowerResidues p hcop = Finset.univ :=
      Finset.eq_univ_of_forall hfull
    rw [← hcard_sub, heq, hcard_univ]
  · intro h2
    have hsub : signedPowerResidues p hcop ⊆ Finset.univ :=
      Finset.subset_univ _
    have heq : signedPowerResidues p hcop = Finset.univ :=
      Finset.eq_of_subset_of_card_le hsub (by rw [hcard_univ, hcard_sub, h2])
    intro u
    rw [heq]
    exact Finset.mem_univ u

/-- For a prime `p ≡ 3 (mod 4)`, `ord_p(2) ∈ {p - 1, (p - 1) / 2}` implies
that the signed powers of two exhaust `(ℤ/pℤ)ˣ`. -/
theorem full_signedPowerResidues_of_orderOf {p : ℕ}
    (hp : p.Prime) (hp4 : p % 4 = 3)
    (hord : orderOf (2 : ZMod p) = p - 1 ∨
      orderOf (2 : ZMod p) = (p - 1) / 2) :
    ∀ u : (ZMod p)ˣ,
      u ∈ signedPowerResidues p
        (Nat.coprime_two_left.mpr (Nat.odd_iff.mpr (by omega))) := by
  have hodd : Odd p := Nat.odd_iff.mpr (by omega)
  rw [full_signedPowerResidues_iff_two_mul_signedOrder hp hodd]
  have h1 := signedOrder_two_prime_pow hp hodd (by decide : 0 < 1)
  rw [signedOrder_two_congr (pow_one p) (two_coprime_odd_pow hodd 1)
      (Nat.coprime_two_left.mpr hodd),
    orderOf_two_zmod_congr (pow_one p)] at h1
  change signedOrder 2 p (Nat.coprime_two_left.mpr hodd) =
    if Even (orderOf (2 : ZMod p)) then
      orderOf (2 : ZMod p) / 2
    else orderOf (2 : ZMod p) at h1
  rw [h1]
  rcases hord with hfull | hhalf
  · have hev : Even (orderOf (2 : ZMod p)) := by
      rw [hfull]
      exact ⟨(p - 1) / 2, by omega⟩
    rw [ite_eq_left hev, hfull]
    omega
  · have hnev : ¬Even (orderOf (2 : ZMod p)) := by
      rw [hhalf]
      intro ⟨k, hk⟩
      omega
    rw [ite_eq_right hnev, hhalf]
    omega

/-- Theorem 4.17 (`dp-1isZero`) of `finite_fields.tex`:
if `p ≡ 3 (mod 4)` is prime and `{±2^r mod p : r ≥ 0} = (ℤ/pℤ)ˣ`,
then `d(p - 1) = 0`. -/
theorem nullitySquare_prime_sub_one_eq_zero_of_full_signedPowerResidues
    {p : ℕ} (hp : p.Prime) (hp4 : p % 4 = 3)
    (hfull : ∀ u : (ZMod p)ˣ,
      u ∈ signedPowerResidues p
        (Nat.coprime_two_left.mpr (Nat.odd_iff.mpr (by omega)))) :
    nullitySquare (p - 1) = 0 := by
  have hodd : Odd p := Nat.odd_iff.mpr (by omega)
  let hcop := Nat.coprime_two_left.mpr hodd
  have h2ρ : 2 * signedOrder 2 p hcop = p - 1 :=
    (full_signedPowerResidues_iff_two_mul_signedOrder hp hodd).mp hfull
  let ρ := signedOrder 2 p hcop
  change 2 * ρ = p - 1 at h2ρ
  have hρ_odd : Odd ρ := Nat.odd_iff.mpr (by omega)
  rw [nullitySquare_eq_fibonacci_gcd_degree,
    gcdDegree_eq_of_dvd_of_common_root_imp odd_one hodd (one_dvd p)]
  · simp
  intro a ha_fib ha_shift
  exfalso
  let K := AlgebraicClosure (ZMod 2)
  obtain ⟨ζ, η, _, _, hζ_gt, hη_gt, hζ_dvd, hη_dvd, haζ, haη, _⟩ :=
    exists_roots_of_common_fib_root hodd a ha_fib ha_shift
  have hζord : orderOf ζ = p :=
    (hp.eq_one_or_self_of_dvd _ hζ_dvd).resolve_left (by omega)
  have hηord : orderOf η = p :=
    (hp.eq_one_or_self_of_dvd _ hη_dvd).resolve_left (by omega)
  have hmoeb : (ArithmeticFunction.moebius p : ZMod 2) = 1 := by
    rw [ArithmeticFunction.moebius_apply_prime hp]
    decide
  let α := ζ + ζ⁻¹
  let β := η + η⁻¹
  let F : IntermediateField (ZMod 2) K := (ZMod 2)⟮α⟯
  let F' : IntermediateField (ZMod 2) K := (ZMod 2)⟮β⟯
  let x : F := ⟨α, IntermediateField.mem_adjoin_simple_self (ZMod 2) α⟩
  let y : F' := ⟨β, IntermediateField.mem_adjoin_simple_self (ZMod 2) β⟩
  have htr_x : Algebra.trace (ZMod 2) F x = 1 := by
    simpa only [hmoeb] using trace_add_inv_eq_moebius hp.one_lt hodd hζord hfull
  have htr_y : Algebra.trace (ZMod 2) F' y = 1 := by
    simpa only [hmoeb] using trace_add_inv_eq_moebius hp.one_lt hodd hηord hfull
  have hαint : IsIntegral (ZMod 2) α :=
    isIntegral_add_inv_of_orderOf ζ hp.pos hζord
  have hβint : IsIntegral (ZMod 2) β :=
    isIntegral_add_inv_of_orderOf η hp.pos hηord
  have hdegF : Module.finrank (ZMod 2) F = ρ :=
    finrank_adjoin_add_inv_eq_signedOrder hp.one_lt hodd hζord
  have hdegF' : Module.finrank (ZMod 2) F' = ρ :=
    finrank_adjoin_add_inv_eq_signedOrder hp.one_lt hodd hηord
  have hα1_eq_β : α + 1 = β := by dsimp [α, β]; rw [← haζ, ← haη]
  have htr_x1_eq_y : Algebra.trace (ZMod 2) F (x + 1) =
      Algebra.trace (ZMod 2) F' y := by
    apply (algebraMap (ZMod 2) K).injective
    have h1 := trace_adjoin_eq_sum_pow_in_ambient α hαint (x + 1)
    have h2 := trace_adjoin_eq_sum_pow_in_ambient β hβint y
    change algebraMap (ZMod 2) K (Algebra.trace (ZMod 2) F (x + 1)) =
      ∑ k ∈ Finset.range (Module.finrank (ZMod 2) F),
        (α + 1) ^ (Nat.card (ZMod 2) ^ k) at h1
    change algebraMap (ZMod 2) K (Algebra.trace (ZMod 2) F' y) =
      ∑ k ∈ Finset.range (Module.finrank (ZMod 2) F'),
        β ^ (Nat.card (ZMod 2) ^ k) at h2
    rw [hdegF, hα1_eq_β] at h1
    rw [hdegF'] at h2
    exact h1.trans h2.symm
  have htr_one : Algebra.trace (ZMod 2) F (1 : F) = 1 := by
    rw [trace_adjoin_one α hαint, hdegF]
    obtain ⟨m, hm⟩ := hρ_odd
    rw [hm]
    push_cast
    simp [CharTwo.two_eq_zero]
  have hlin : Algebra.trace (ZMod 2) F (x + 1) =
      Algebra.trace (ZMod 2) F x + Algebra.trace (ZMod 2) F 1 :=
    map_add (Algebra.trace (ZMod 2) F) x 1
  rw [htr_x1_eq_y, htr_y, htr_x, htr_one] at hlin
  exact absurd hlin (by decide)

/-- Theorem 4.17 (`dp-1isZero`) of `finite_fields.tex` in the equivalent
order form: if `p ≡ 3 (mod 4)` is prime and
`ord_p(2) ∈ {p - 1, (p - 1) / 2}`, then `d(p - 1) = 0`. -/
theorem nullitySquare_prime_sub_one_eq_zero_of_orderOf
    {p : ℕ} (hp : p.Prime) (hp4 : p % 4 = 3)
    (hord : orderOf (2 : ZMod p) = p - 1 ∨
      orderOf (2 : ZMod p) = (p - 1) / 2) :
    nullitySquare (p - 1) = 0 :=
  nullitySquare_prime_sub_one_eq_zero_of_full_signedPowerResidues hp hp4
    (full_signedPowerResidues_of_orderOf hp hp4 hord)

end LightsOutNumberTheory
