import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure
import Mathlib.Tactic.NormNum.Prime
import LightsOut.FieldExtensionDegree
import LightsOut.FieldTraceMoebius
import LightsOut.GridFibonacciRoots
import LightsOut.GridNullityRecurrence
import LightsOut.GridSmallFibonacci
import LightsOut.PrimePowerOrder
import LightsOut.SignedOrderPrimePower

/-! Prime-power stabilization of square-grid nullity, Theorem 4.12 and
Corollary 4.13 of `finite_fields.tex`. -/

namespace LightsOutNumberTheory

open Polynomial IntermediateField GridFibonacci

private theorem orderOf_two_zmod_congr {m n : ℕ} (h : m = n) :
    orderOf (2 : ZMod m) = orderOf (2 : ZMod n) := by
  subst h
  rfl

private theorem signedOrder_two_congr {m n : ℕ} (h : m = n)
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
  have h1 : signedOrder 2 (p ^ 1) (two_coprime_odd_pow hodd 1) =
      if Even (orderOf (2 : ZMod (p ^ 1))) then
        orderOf (2 : ZMod (p ^ 1)) / 2
      else orderOf (2 : ZMod (p ^ 1)) :=
    signedOrder_two_prime_pow hp hodd (by decide)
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
  · have hem : Even (h * m) := heven_iff.mpr he
    simp only [ite_eq_left he, ite_eq_left hem]
    obtain ⟨k, hk⟩ := even_iff_exists_two_mul.mp he
    have hdiv1 : 2 * k * m / 2 = k * m := by
      rw [show 2 * k * m = 2 * (k * m) by ring]
      exact Nat.mul_div_right (k * m) (by decide : 0 < 2)
    have hdiv2 : 2 * k / 2 = k :=
      Nat.mul_div_right k (by decide : 0 < 2)
    rw [hk, hdiv1, hdiv2]
  · have hem : ¬Even (h * m) := fun hm' => he (heven_iff.mp hm')
    simp only [ite_eq_right he, ite_eq_right hem]

private theorem zmod_two_pow_eq_one_iff' (m r : ℕ) :
    (2 : ZMod m) ^ r = 1 ↔ m ∣ 2 ^ r - 1 := by
  have hpos : 1 ≤ 2 ^ r := one_le_pow₀ (by decide)
  calc
    (2 : ZMod m) ^ r = 1 ↔
        ((1 : ℕ) : ZMod m) = ((2 ^ r : ℕ) : ZMod m) := by
          simp only [Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one, eq_comm]
    _ ↔ 1 ≡ 2 ^ r [MOD m] := ZMod.natCast_eq_natCast_iff 1 (2 ^ r) m
    _ ↔ m ∣ 2 ^ r - 1 := Nat.modEq_iff_dvd' hpos

/-- For an element `z` of exact order `p^j` in characteristic two, with
`H` the order of `2` modulo `p^(j-1)` above the plateau, the Frobenius orbit
sum over `p` steps vanishes. -/
private theorem sum_frobenius_step_eq_zero {K : Type*} [Field K]
    {p j H : ℕ} (hj : 2 ≤ j)
    (hdiv_prev : p ^ (j - 1) ∣ 2 ^ H - 1)
    (hndiv_curr : ¬p ^ j ∣ 2 ^ H - 1)
    {z : K} (hz : orderOf z = p ^ j) :
    ∑ t ∈ Finset.range p, z ^ (2 ^ (H * t)) = 0 := by
  let ω : K := z ^ (2 ^ H - 1)
  have hpos : 1 ≤ 2 ^ H := one_le_pow₀ (by decide)
  have hz_pow : z ^ (p ^ j) = 1 := hz ▸ pow_orderOf_eq_one z
  have hz_step : z ^ (2 ^ H) = z * ω := by
    dsimp [ω]
    rw [← pow_succ', Nat.sub_add_cancel hpos]
  have hω_pow_p : ω ^ p = 1 := by
    obtain ⟨d, hd⟩ := hdiv_prev
    have hmul : (2 ^ H - 1) * p = p ^ j * d := by
      rw [hd]
      calc
        p ^ (j - 1) * d * p = p ^ (j - 1) * p * d := by ring
        _ = p ^ j * d := by rw [← pow_succ, show j - 1 + 1 = j by omega]
    dsimp [ω]
    rw [← pow_mul, hmul, pow_mul, hz_pow, one_pow]
  have hω_ne_one : ω ≠ 1 := by
    intro h1
    apply hndiv_curr
    rw [← hz]
    exact (orderOf_dvd_iff_pow_eq_one).mpr h1
  have hp_dvd : p ∣ 2 ^ H - 1 :=
    (dvd_pow_self p (by omega : j - 1 ≠ 0)).trans hdiv_prev
  have hω_fix : ω ^ (2 ^ H) = ω := by
    obtain ⟨d, hd⟩ := hp_dvd
    have h1 : ω ^ (2 ^ H - 1) = 1 := by
      rw [hd, pow_mul, hω_pow_p, one_pow]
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
    have hmul := geom_sum_mul ω p
    rw [hω_pow_p, sub_self] at hmul
    exact (mul_eq_zero.mp hmul).resolve_right (sub_ne_zero.mpr hω_ne_one)
  calc
    ∑ t ∈ Finset.range p, z ^ (2 ^ (H * t)) =
        ∑ t ∈ Finset.range p, z * ω ^ t :=
      Finset.sum_congr rfl (fun t _ => hiter t)
    _ = z * ∑ t ∈ Finset.range p, ω ^ t := (Finset.mul_sum _ _ _).symm
    _ = 0 := by rw [hgeom, mul_zero]

private theorem orderOf_inv_field {K : Type*} [Field K] (z : K) :
    orderOf z⁻¹ = orderOf z := by
  apply Nat.dvd_antisymm
  · rw [orderOf_dvd_iff_pow_eq_one, inv_pow, pow_orderOf_eq_one, inv_one]
  · have h : (z⁻¹) ^ orderOf z⁻¹ = 1 := pow_orderOf_eq_one z⁻¹
    rw [inv_pow, inv_eq_one] at h
    exact (orderOf_dvd_iff_pow_eq_one).mpr h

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
  have hh_pos : 0 < h := by
    have : NeZero p := ⟨hp.ne_zero⟩
    have hcop : Nat.Coprime 2 p := Nat.coprime_two_left.mpr hodd
    exact ((ZMod.isUnit_iff_coprime 2 p).mpr hcop).isOfFinOrder.orderOf_pos
  have hc_pos : 1 ≤ c := by
    have hdiv : p ∣ 2 ^ h - 1 :=
      (zmod_two_pow_eq_one_iff' p h).mp (pow_orderOf_eq_one _)
    have hne : 2 ^ h - 1 ≠ 0 := by
      have : 1 < 2 ^ h := Nat.one_lt_pow hh_pos.ne' (by decide)
      omega
    exact (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mp
      (by simpa using hdiv)
  have hj2 : 2 ≤ j := by omega
  let H := orderOf (2 : ZMod (p ^ (j - 1)))
  have hdiv_prev : p ^ (j - 1) ∣ 2 ^ H - 1 :=
    (zmod_two_pow_eq_one_iff' (p ^ (j - 1)) H).mp (pow_orderOf_eq_one _)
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
    rw [← zmod_two_pow_eq_one_iff', ← orderOf_dvd_iff_pow_eq_one, hord_curr]
    intro hdvd
    have hle := Nat.le_of_dvd hH_pos hdvd
    have hgt : 1 < p := hp.one_lt
    nlinarith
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
  rw [sum_frobenius_step_eq_zero hj2 hdiv_prev hndiv_curr hζ,
    sum_frobenius_step_eq_zero hj2 hdiv_prev hndiv_curr
      ((orderOf_inv_field ζ).trans hζ),
    sum_frobenius_step_eq_zero hj2 hdiv_prev hndiv_curr hη,
    sum_frobenius_step_eq_zero hj2 hdiv_prev hndiv_curr
      ((orderOf_inv_field η).trans hη)] at hsum_all
  simp only [add_zero, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    mul_one] at hsum_all
  obtain ⟨m, rfl⟩ := hodd
  have hp_one : ((2 * m + 1 : ℕ) : K) = 1 := by
    push_cast
    simp [CharTwo.two_eq_zero]
  exact one_ne_zero (hp_one ▸ hsum_all)

private theorem adjoin_add_one_eq {K : Type*} [Field K] [CharP K 2]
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
  have hpk_not_even : ¬Even (p ^ k) :=
    Nat.not_even_iff_odd.mpr (Odd.pow hodd)
  have hpc_not_even : ¬Even (p ^ c) :=
    Nat.not_even_iff_odd.mpr (Odd.pow hodd)
  rcases (eval₂_fib_eq_zero_iff (p ^ k) a).mp ha1 with ⟨_, hev⟩ |
      ⟨ζ, hζ1, hζpow, haζ⟩
  · exact False.elim (hpk_not_even hev)
  rcases (eval₂_fib_eq_zero_iff (p ^ k) (a + 1)).mp ha2 with ⟨_, hev⟩ |
      ⟨η, hη1, hηpow, haη⟩
  · exact False.elim (hpk_not_even hev)
  obtain ⟨j, _, hζord⟩ :=
    (Nat.dvd_prime_pow hp).mp ((orderOf_dvd_iff_pow_eq_one).mpr hζpow)
  obtain ⟨ℓ, _, hηord⟩ :=
    (Nat.dvd_prime_pow hp).mp ((orderOf_dvd_iff_pow_eq_one).mpr hηpow)
  have hj_pos : 0 < j := by
    by_contra hj0
    have hj0' : j = 0 := by omega
    rw [hj0', pow_zero, orderOf_eq_one_iff] at hζord
    exact hζ1 hζord
  have hℓ_pos : 0 < ℓ := by
    by_contra hℓ0
    have hℓ0' : ℓ = 0 := by omega
    rw [hℓ0', pow_zero, orderOf_eq_one_iff] at hηord
    exact hη1 hηord
  have hpj_gt : 1 < p ^ j := Nat.one_lt_pow hj_pos.ne' hp.one_lt
  have hpℓ_gt : 1 < p ^ ℓ := Nat.one_lt_pow hℓ_pos.ne' hp.one_lt
  have hdegζ := finrank_adjoin_add_inv_eq_signedOrder hpj_gt
    (Odd.pow hodd) hζord
  have hdegη := finrank_adjoin_add_inv_eq_signedOrder hpℓ_gt
    (Odd.pow hodd) hηord
  rw [← haζ] at hdegζ
  rw [← haη, adjoin_add_one_eq a] at hdegη
  have hsigned_eq :
      signedOrder 2 (p ^ j) (two_coprime_odd_pow hodd j) =
        signedOrder 2 (p ^ ℓ) (two_coprime_odd_pow hodd ℓ) :=
    hdegζ.symm.trans hdegη
  rw [signedOrder_two_prime_pow_eq hp hodd hj_pos,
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
  let g := gcd P Q
  by_cases hg : g = 0
  · simp [g, hg]
  · obtain ⟨u, v, huv⟩ := isCoprime_div_gcd_div_gcd_of_gcd_ne_zero hg
    have hmulP : g * (P / g) = P :=
      EuclideanDomain.mul_div_cancel' hg (gcd_dvd_left P Q)
    have hmulQ : g * (Q / g) = Q :=
      EuclideanDomain.mul_div_cancel' hg (gcd_dvd_right P Q)
    have hcomb : u * P + v * Q = g := by
      let p' := P / g
      let q' := Q / g
      change u * p' + v * q' = 1 at huv
      change g * p' = P at hmulP
      change g * q' = Q at hmulQ
      calc
        u * P + v * Q = u * (g * p') + v * (g * q') := by rw [hmulP, hmulQ]
        _ = g * (u * p' + v * q') := by ring
        _ = g * 1 := by rw [huv]
        _ = g := mul_one g
    have heval := congrArg (eval₂ f a) hcomb
    simpa only [eval₂_add, eval₂_mul, hP, hQ, mul_zero, add_zero] using
      heval.symm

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
        q = normalize q := (OreGCD.normalize_f2_poly q).symm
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

/-- Polynomial form of Theorem 4.12: for an odd prime `p` and `k ≥ c`,
the square-grid Fibonacci gcd at `p^k` equals that at `p^c`. -/
theorem gcdDegree_prime_pow_eq_plateau {p k : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hk : padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ≤ k) :
    let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
    gcdDegree (p ^ k - 1) (p ^ k - 1) =
      gcdDegree (p ^ c - 1) (p ^ c - 1) := by
  intro c
  have hpk_pos : 0 < p ^ k := pow_pos hp.pos k
  have hpc_pos : 0 < p ^ c := pow_pos hp.pos c
  have hpk_succ : p ^ k - 1 + 1 = p ^ k := by omega
  have hpc_succ : p ^ c - 1 + 1 = p ^ c := by omega
  have hle : gcdDegree (p ^ c - 1) (p ^ c - 1) ≤
      gcdDegree (p ^ k - 1) (p ^ k - 1) := by
    apply gcdDegree_mono_of_dvd <;>
      rw [hpc_succ, hpk_succ] <;>
      exact pow_dvd_pow p hk
  apply le_antisymm _ hle
  obtain ⟨rk, hrk⟩ := Odd.pow (n := k) hodd
  obtain ⟨rc, hrc⟩ := Odd.pow (n := c) hodd
  let Rk := fib (rk + 1) + fib rk
  let Rc := fib (rc + 1) + fib rc
  let Gk := gcd Rk (Rk.comp (X + 1))
  let Gc := gcd Rc (Rc.comp (X + 1))
  have hfib_k : fib (p ^ k) = Rk ^ 2 := by
    rw [hrk]
    exact fib_odd_square rk
  have hfib_c : fib (p ^ c) = Rc ^ 2 := by
    rw [hrc]
    exact fib_odd_square rc
  have hgcd_k :
      gcd (fib (p ^ k)) ((fib (p ^ k)).comp (X + 1)) = Gk ^ 2 := by
    rw [hfib_k, pow_comp, OreGCD.gcd_sq_f2_polynomial]
  have hgcd_c :
      gcd (fib (p ^ c)) ((fib (p ^ c)).comp (X + 1)) = Gc ^ 2 := by
    rw [hfib_c, pow_comp, OreGCD.gcd_sq_f2_polynomial]
  have hGk_sq : Squarefree Gk :=
    Squarefree.gcd_left _ (fib_odd_square_root_squarefree rk)
  have hGc0 : Gc ^ 2 ≠ 0 := by
    rw [← hgcd_c]
    intro hg
    have h0 := ((gcd_eq_zero_iff _ _).mp hg).1
    rw [← hpc_succ] at h0
    exact fib_succ_ne_zero (p ^ c - 1) h0
  have hdvd : Gk ∣ Gc := by
    apply dvd_of_squarefree_of_root_imp hGk_sq
    intro a ha
    let f : ZMod 2 →+* AlgebraicClosure (ZMod 2) :=
      ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))
    have ha_sq : eval₂ f a (Gk ^ 2) = 0 := by
      rw [pow_two, eval₂_mul, ha, zero_mul]
    have ha_fib_k : eval₂ f a (fib (p ^ k)) = 0 := by
      have hd : Gk ^ 2 ∣ fib (p ^ k) :=
        hgcd_k ▸ gcd_dvd_left (fib (p ^ k)) ((fib (p ^ k)).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      rw [hq, eval₂_mul, ha_sq, zero_mul]
    have ha_shift_k : eval₂ f (a + 1) (fib (p ^ k)) = 0 := by
      have hd : Gk ^ 2 ∣ (fib (p ^ k)).comp (X + 1) :=
        hgcd_k ▸ gcd_dvd_right (fib (p ^ k)) ((fib (p ^ k)).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      have hcomp : eval₂ f a ((fib (p ^ k)).comp (X + 1)) = 0 := by
        rw [hq, eval₂_mul, ha_sq, zero_mul]
      simpa [eval₂_comp] using hcomp
    obtain ⟨ha_fib_c, ha_shift_c⟩ :=
      common_root_fib_prime_pow_imp_plateau hp hodd a ha_fib_k ha_shift_k
    have hshift_eval : eval₂ f a ((fib (p ^ c)).comp (X + 1)) = 0 := by
      simpa [eval₂_comp] using ha_shift_c
    have ha_Gc_sq : eval₂ f a (Gc ^ 2) = 0 := by
      rw [← hgcd_c]
      exact eval₂_gcd_eq_zero f a ha_fib_c hshift_eval
    rw [pow_two, eval₂_mul] at ha_Gc_sq
    exact (mul_eq_zero.mp ha_Gc_sq).elim id id
  unfold gcdDegree
  rw [hpk_succ, hpc_succ, hgcd_k, hgcd_c]
  exact Polynomial.natDegree_le_of_dvd (pow_dvd_pow_of_dvd hdvd 2) hGc0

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
    have h0 : nullitySquare 0 = 0 := by
      rw [nullitySquare_eq_fibonacci_gcd_degree, gcdDegree_zero_left]
    simp only [mul_one, h0, mul_zero, zero_add,
      show ¬(3 ∣ 1) by decide, ite_false] at hrec_k hrec_1
    simpa using hrec_k.trans hrec_1.symm
  · have hodd : Odd p := hp.odd_of_ne_two hp2
    let h := orderOf (2 : ZMod p)
    have hh_pos : 0 < h := by
      have : NeZero p := ⟨hp.ne_zero⟩
      have hcop : Nat.Coprime 2 p := Nat.coprime_two_left.mpr hodd
      exact ((ZMod.isUnit_iff_coprime 2 p).mpr hcop).isOfFinOrder.orderOf_pos
    have hdiv : p ∣ 2 ^ h - 1 :=
      (zmod_two_pow_eq_one_iff' p h).mp (pow_orderOf_eq_one _)
    have hne : 2 ^ h - 1 ≠ 0 := by
      have : 1 < 2 ^ h := Nat.one_lt_pow hh_pos.ne' (by decide)
      omega
    have hnotSq : ¬p ^ 2 ∣ 2 ^ h - 1 :=
      fun hsq => hnot ((isWieferichPrime_iff_orderOf hp hodd).mpr hsq)
    have hc1 : padicValNat p (2 ^ h - 1) = 1 := by
      have hlo : 1 ≤ padicValNat p (2 ^ h - 1) :=
        (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mp
          (by simpa using hdiv)
      have hhi : padicValNat p (2 ^ h - 1) < 2 := by
        by_contra hge
        exact hnotSq ((padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mpr
          (by omega))
      omega
    have hstab := nullitySquare_prime_pow_eq_plateau hp hodd
      (by omega : padicValNat p (2 ^ h - 1) ≤ k)
    dsimp only at hstab
    rw [hc1, pow_one] at hstab
    exact hstab

/-- **External computational certificate (not proved in Lean):**
`d(1093² - 1) = 0` for the first known Wieferich prime `p = 1093`.

Verified by exact packed Fibonacci-polynomial GCD in
`code/ai_prototypes/wieferich_check.py` and finite-field search in
`code/ai_prototypes/five_term_char2.py`; see `finite_fields.tex`,
Corollary 4.14 (`pk-1Equalsp-1Wieferich`). -/
axiom nullitySquare_1093_sq_sub_one : nullitySquare (1093 ^ 2 - 1) = 0

/-- **External computational certificate (not proved in Lean):**
`d(3511² - 1) = 0` for the second known Wieferich prime `p = 3511`.

Verified by exact packed Fibonacci-polynomial GCD in
`code/ai_prototypes/wieferich_check.py` and finite-field search in
`code/ai_prototypes/five_term_char2.py`; see `finite_fields.tex`,
Corollary 4.14 (`pk-1Equalsp-1Wieferich`). -/
axiom nullitySquare_3511_sq_sub_one : nullitySquare (3511 ^ 2 - 1) = 0

/-- `d(1093 - 1) = 0`, deduced from `d(1093² - 1) = 0` by grid tiling. -/
theorem nullitySquare_1093_sub_one : nullitySquare (1093 - 1) = 0 := by
  have hle := nullitySquare_mul_sub_one_ge_via_fibonacci 1093 1093
    (by decide) (by decide)
  rw [show 1093 * 1093 = 1093 ^ 2 by ring,
    nullitySquare_1093_sq_sub_one] at hle
  exact Nat.eq_zero_of_le_zero hle

/-- `d(3511 - 1) = 0`, deduced from `d(3511² - 1) = 0` by grid tiling. -/
theorem nullitySquare_3511_sub_one : nullitySquare (3511 - 1) = 0 := by
  have hle := nullitySquare_mul_sub_one_ge_via_fibonacci 3511 3511
    (by decide) (by decide)
  rw [show 3511 * 3511 = 3511 ^ 2 by ring,
    nullitySquare_3511_sq_sub_one] at hle
  exact Nat.eq_zero_of_le_zero hle

private theorem prime_1093 : Nat.Prime 1093 := by norm_num

private theorem prime_3511 : Nat.Prime 3511 := by norm_num

private theorem padicValNat_orderOf_eq_two_of_zmod_pow {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hsq : (2 : ZMod (p ^ 2)) ^ (p - 1) = 1)
    (hcube : (2 : ZMod (p ^ 3)) ^ (p - 1) ≠ 1) :
    padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) = 2 := by
  let h := orderOf (2 : ZMod p)
  have : Fact p.Prime := ⟨hp⟩
  have hp_not_two : p ≠ 2 := by
    intro he
    subst p
    exact (Nat.not_even_iff_odd.mpr hodd) ⟨1, by decide⟩
  have ha0 : (2 : ZMod p) ≠ 0 := by
    intro he
    have h2 : p ∣ 2 := (ZMod.natCast_eq_zero_iff 2 p).mp he
    exact hp_not_two ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp h2)
  have hh : 0 < h := by
    have : NeZero p := ⟨hp.ne_zero⟩
    have hcop : Nat.Coprime 2 p := Nat.coprime_two_left.mpr hodd
    exact ((ZMod.isUnit_iff_coprime 2 p).mpr hcop).isOfFinOrder.orderOf_pos
  have hdiv : p ∣ 2 ^ h - 1 :=
    (zmod_two_pow_eq_one_iff' p h).mp (pow_orderOf_eq_one _)
  obtain ⟨k, hk_eq⟩ := ZMod.orderOf_dvd_card_sub_one ha0
  have hpk : h * k = p - 1 := hk_eq.symm
  have hpgt : 1 < p := hp.one_lt
  have hp1 : 0 < p - 1 := by omega
  have hkpos : 0 < k := by
    by_contra hknot
    have hkzero : k = 0 := by omega
    rw [hkzero, mul_zero] at hpk
    omega
  have hplt : k < p := by
    have hkdiv : k ∣ p - 1 := ⟨h, by simpa only [mul_comm] using hpk.symm⟩
    have hkle : k ≤ p - 1 := Nat.le_of_dvd hp1 hkdiv
    omega
  have hnot : ¬p ∣ k := Nat.not_dvd_of_pos_of_lt hkpos hplt
  have hval : padicValNat p (2 ^ (p - 1) - 1) =
      padicValNat p (2 ^ h - 1) := by
    rw [← hpk, padicValNat_two_pow_mul_sub_one hp hodd hh hkpos hdiv,
      padicValNat.eq_zero_of_not_dvd hnot, add_zero]
  have hne : 2 ^ (p - 1) - 1 ≠ 0 := by
    have hpow : 1 < 2 ^ (p - 1) := Nat.one_lt_pow (by omega) (by decide)
    omega
  have hdvd2 : p ^ 2 ∣ 2 ^ (p - 1) - 1 :=
    (zmod_two_pow_eq_one_iff' (p ^ 2) (p - 1)).mp hsq
  have hndvd3 : ¬p ^ 3 ∣ 2 ^ (p - 1) - 1 :=
    fun hd => hcube ((zmod_two_pow_eq_one_iff' (p ^ 3) (p - 1)).mpr hd)
  have hge2 : 2 ≤ padicValNat p (2 ^ (p - 1) - 1) :=
    (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mp hdvd2
  have hlt3 : padicValNat p (2 ^ (p - 1) - 1) < 3 := by
    by_contra hge3
    exact hndvd3 ((padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mpr
      (by omega))
  rw [← hval]
  omega

/-- The stabilization exponent `c_1093 = v_1093(2^(ord_1093(2)) - 1)` is `2`. -/
theorem wieferich_depth_1093 :
    padicValNat 1093 (2 ^ orderOf (2 : ZMod 1093) - 1) = 2 := by
  apply padicValNat_orderOf_eq_two_of_zmod_pow prime_1093 (by decide)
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
  apply padicValNat_orderOf_eq_two_of_zmod_pow prime_3511 (by decide)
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

/-- Corollary 4.14 (`pk-1Equalsp-1Wieferich`) of `finite_fields.tex` for
`p = 1093`: for every `k ≥ 1`, `d(1093^k - 1) = 0`. -/
theorem nullitySquare_1093_pow_sub_one (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (1093 ^ k - 1) = 0 := by
  by_cases hk1 : k = 1
  · subst k
    simpa using nullitySquare_1093_sub_one
  · have hk2 : 2 ≤ k := by omega
    have hstab :
        nullitySquare (1093 ^ k - 1) =
          nullitySquare
            (1093 ^ padicValNat 1093 (2 ^ orderOf (2 : ZMod 1093) - 1) - 1) :=
      nullitySquare_prime_pow_eq_plateau prime_1093 (by decide)
        (by rw [wieferich_depth_1093]; exact hk2)
    rw [wieferich_depth_1093, nullitySquare_1093_sq_sub_one] at hstab
    exact hstab

/-- Corollary 4.14 (`pk-1Equalsp-1Wieferich`) of `finite_fields.tex` for
`p = 3511`: for every `k ≥ 1`, `d(3511^k - 1) = 0`. -/
theorem nullitySquare_3511_pow_sub_one (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (3511 ^ k - 1) = 0 := by
  by_cases hk1 : k = 1
  · subst k
    simpa using nullitySquare_3511_sub_one
  · have hk2 : 2 ≤ k := by omega
    have hstab :
        nullitySquare (3511 ^ k - 1) =
          nullitySquare
            (3511 ^ padicValNat 3511 (2 ^ orderOf (2 : ZMod 3511) - 1) - 1) :=
      nullitySquare_prime_pow_eq_plateau prime_3511 (by decide)
        (by rw [wieferich_depth_3511]; exact hk2)
    rw [wieferich_depth_3511, nullitySquare_3511_sq_sub_one] at hstab
    exact hstab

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
  have h0 : nullitySquare 0 = 0 := by
    rw [nullitySquare_eq_fibonacci_gcd_degree, gcdDegree_zero_left]
  by_cases hm : m = 0
  · subst m
    simp [h0, show ¬(3 ∣ 1) by decide]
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
  have ⟨r, hr⟩ := hodd
  let Rp := fib (r + 1) + fib r
  let Gp := gcd Rp (Rp.comp (X + 1))
  have hfib_p : fib p = Rp ^ 2 := by
    rw [hr]
    exact fib_odd_square r
  have hgcd_p : gcd (fib p) ((fib p).comp (X + 1)) = Gp ^ 2 := by
    rw [hfib_p, pow_comp, OreGCD.gcd_sq_f2_polynomial]
  have hGp_sq : Squarefree Gp :=
    Squarefree.gcd_left _ (fib_odd_square_root_squarefree r)
  have hdvd_one : Gp ∣ 1 := by
    apply dvd_of_squarefree_of_root_imp hGp_sq
    intro a ha
    exfalso
    let K := AlgebraicClosure (ZMod 2)
    let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
    have ha_sq : eval₂ f a (Gp ^ 2) = 0 := by
      rw [pow_two, eval₂_mul, ha, zero_mul]
    have ha_fib : eval₂ f a (fib p) = 0 := by
      have hd : Gp ^ 2 ∣ fib p :=
        hgcd_p ▸ gcd_dvd_left (fib p) ((fib p).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      rw [hq, eval₂_mul, ha_sq, zero_mul]
    have ha_shift : eval₂ f (a + 1) (fib p) = 0 := by
      have hd : Gp ^ 2 ∣ (fib p).comp (X + 1) :=
        hgcd_p ▸ gcd_dvd_right (fib p) ((fib p).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      have hcomp : eval₂ f a ((fib p).comp (X + 1)) = 0 := by
        rw [hq, eval₂_mul, ha_sq, zero_mul]
      simpa [eval₂_comp] using hcomp
    have hp_not_even : ¬Even p := Nat.not_even_iff_odd.mpr hodd
    rcases (eval₂_fib_eq_zero_iff p a).mp ha_fib with ⟨_, hev⟩ |
        ⟨ζ, hζ1, hζpow, haζ⟩
    · exact hp_not_even hev
    rcases (eval₂_fib_eq_zero_iff p (a + 1)).mp ha_shift with ⟨_, hev⟩ |
        ⟨η, hη1, hηpow, haη⟩
    · exact hp_not_even hev
    have hζord : orderOf ζ = p := by
      rcases hp.eq_one_or_self_of_dvd (orderOf ζ)
          ((orderOf_dvd_iff_pow_eq_one).mpr hζpow) with h1 | hp'
      · exact False.elim (hζ1 (orderOf_eq_one_iff.mp h1))
      · exact hp'
    have hηord : orderOf η = p := by
      rcases hp.eq_one_or_self_of_dvd (orderOf η)
          ((orderOf_dvd_iff_pow_eq_one).mpr hηpow) with h1 | hp'
      · exact False.elim (hη1 (orderOf_eq_one_iff.mp h1))
      · exact hp'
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
      have hm := trace_add_inv_eq_moebius hp.one_lt hodd hζord hfull
      simpa only [hmoeb] using hm
    have htr_y : Algebra.trace (ZMod 2) F' y = 1 := by
      have hm := trace_add_inv_eq_moebius hp.one_lt hodd hηord hfull
      simpa only [hmoeb] using hm
    have hαint : IsIntegral (ZMod 2) α :=
      isIntegral_add_inv_of_orderOf ζ hp.pos hζord
    have hβint : IsIntegral (ZMod 2) β :=
      isIntegral_add_inv_of_orderOf η hp.pos hηord
    have hdegF : Module.finrank (ZMod 2) F = ρ :=
      finrank_adjoin_add_inv_eq_signedOrder hp.one_lt hodd hζord
    have hdegF' : Module.finrank (ZMod 2) F' = ρ :=
      finrank_adjoin_add_inv_eq_signedOrder hp.one_lt hodd hηord
    have hα1_eq_β : α + 1 = β := by
      dsimp [α, β]
      rw [← haζ, ← haη]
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
  have hGp_one : Gp = 1 := by
    have hu : IsUnit Gp := isUnit_iff_dvd_one.mpr hdvd_one
    calc
      Gp = normalize Gp := (OreGCD.normalize_f2_poly Gp).symm
      _ = 1 := normalize_eq_one.mpr hu
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  unfold gcdDegree
  have hp_succ : p - 1 + 1 = p := Nat.sub_add_cancel hp.pos
  rw [hp_succ, hgcd_p, hGp_one, one_pow, natDegree_one]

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
