import Mathlib.Data.Nat.Factorization.Basic
import LightsOut.NumberTheory.PrimePowerStabilization

/-! Finite-support variables, `S`-truncation, and order growth after
truncation: Definition 4.18 and Lemma 4.19 (`orderGrowthTruncation`) of
`finite_fields.tex`. -/

namespace LightsOutNumberTheory

open Polynomial IntermediateField GridFibonacci

/-- `h_p = ord_p(2)` in Definition 4.18 (`finiteSupportVariables`) of
`finite_fields.tex`. -/
noncomputable def ordTwoMod (p : ℕ) : ℕ :=
  orderOf (2 : ZMod p)

/-- `c_p = v_p(2^(h_p) - 1)` in Definition 4.18 (`finiteSupportVariables`) of
`finite_fields.tex`. -/
noncomputable def wieferichDepth (p : ℕ) : ℕ :=
  padicValNat p (2 ^ ordTwoMod p - 1)

/-- `a_p(S) = max_{q ∈ S} v_p(h_q)` in Definition 4.18
(`finiteSupportVariables`) of `finite_fields.tex`. -/
noncomputable def crossOrderValuation (S : Finset ℕ) (p : ℕ) : ℕ :=
  S.sup (fun q => padicValNat p (ordTwoMod q))

/-- `C_p(S) = c_p + a_p(S)` in Definition 4.18 (`finiteSupportVariables`) of
`finite_fields.tex`. -/
noncomputable def supportThreshold (S : Finset ℕ) (p : ℕ) : ℕ :=
  wieferichDepth p + crossOrderValuation S p

/-- A positive integer `N` is supported on a finite set `S` when every prime
divisor of `N` belongs to `S`. -/
def IsSupportedOn (S : Finset ℕ) (N : ℕ) : Prop :=
  0 < N ∧ ∀ p : ℕ, p.Prime → p ∣ N → p ∈ S

/-- Definition 4.18 (`S-truncation`) of `finite_fields.tex`:
`N^♭ = ∏_{p ∈ S} p^min(v_p(N), C_p(S))`. -/
noncomputable def sTruncation (S : Finset ℕ) (N : ℕ) : ℕ :=
  ∏ p ∈ S, p ^ min (padicValNat p N) (supportThreshold S p)

theorem le_crossOrderValuation {S : Finset ℕ} {p q : ℕ} (hq : q ∈ S) :
    padicValNat p (ordTwoMod q) ≤ crossOrderValuation S p :=
  Finset.le_sup (f := fun r => padicValNat p (ordTwoMod r)) hq

theorem wieferichDepth_le_supportThreshold (S : Finset ℕ) (p : ℕ) :
    wieferichDepth p ≤ supportThreshold S p :=
  Nat.le_add_right _ _

private theorem ordTwoMod_pos {p : ℕ} (hp : p.Prime) (hodd : Odd p) :
    0 < ordTwoMod p :=
  two_order_pos hp hodd

private theorem one_le_wieferichDepth {p : ℕ} (hp : p.Prime) (hodd : Odd p) :
    1 ≤ wieferichDepth p :=
  one_le_padicValNat_two_pow_orderOf hp hodd

private theorem prod_prime_pow_dvd {S : Finset ℕ}
    (hS : ∀ p ∈ S, p.Prime) (e : ℕ → ℕ) {M : ℕ}
    (hdvd : ∀ p ∈ S, p ^ e p ∣ M) :
    (∏ p ∈ S, p ^ e p) ∣ M := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | @insert p s hp_not_mem ih =>
      rw [Finset.prod_insert hp_not_mem]
      have hp : p.Prime := hS p (Finset.mem_insert_self p s)
      have hcop : Nat.Coprime (p ^ e p) (∏ q ∈ s, q ^ e q) := by
        apply Nat.Coprime.prod_right
        intro q hq
        have hq_prime : q.Prime := hS q (Finset.mem_insert_of_mem hq)
        have hne : p ≠ q := fun he => hp_not_mem (he ▸ hq)
        exact ((Nat.coprime_primes hp hq_prime).mpr hne).pow (e p) (e q)
      exact hcop.mul_dvd_of_dvd_of_dvd
        (hdvd p (Finset.mem_insert_self p s))
        (ih (fun q hq => hS q (Finset.mem_insert_of_mem hq))
          (fun q hq => hdvd q (Finset.mem_insert_of_mem hq)))

/-- Every positive integer `N` supported on a set `S` of primes is the
product of `p^(v_p(N))` over `p ∈ S`. -/
theorem prod_pow_padicValNat_eq_self {S : Finset ℕ}
    (hS : ∀ p ∈ S, p.Prime) {N : ℕ} (hsupp : IsSupportedOn S N) :
    ∏ p ∈ S, p ^ padicValNat p N = N := by
  rcases hsupp with ⟨hN_pos, hmem⟩
  have hsub : N.primeFactors ⊆ S := by
    intro p hp
    rcases Nat.mem_primeFactors.mp hp with ⟨hp_prime, hp_dvd, _⟩
    exact hmem p hp_prime hp_dvd
  have hprod_sub :
      ∏ p ∈ N.primeFactors, p ^ padicValNat p N =
        ∏ p ∈ S, p ^ padicValNat p N := by
    apply Finset.prod_subset hsub
    intro p hpS hp_not
    have hp_prime : p.Prime := hS p hpS
    have hndvd : ¬p ∣ N := fun hd =>
      hp_not (Nat.mem_primeFactors.mpr ⟨hp_prime, hd, hN_pos.ne'⟩)
    rw [padicValNat.eq_zero_of_not_dvd hndvd, pow_zero]
  have hfac : ∏ p ∈ N.primeFactors, p ^ padicValNat p N = N := by
    have h := Nat.prod_factorization_pow_eq_self hN_pos.ne'
    have hsupp_eq :
        ∏ p ∈ N.primeFactors, p ^ padicValNat p N =
          N.factorization.prod (· ^ ·) := by
      rw [Finsupp.prod, Nat.support_factorization]
      apply Finset.prod_congr rfl
      intro p hp
      have hp_prime : p.Prime := (Nat.mem_primeFactors.mp hp).1
      rw [Nat.factorization_def N hp_prime]
    exact hsupp_eq.trans h
  exact hprod_sub.symm.trans hfac

/-- For `Q` supported on `S`, `Q` factors as `Q^♭ * ∏_{p ∈ S} p^(v_p(Q) - C_p(S))`. -/
theorem eq_sTruncation_mul_quotient {S : Finset ℕ}
    (hS : ∀ p ∈ S, p.Prime) {Q : ℕ} (hsupp : IsSupportedOn S Q) :
    Q = sTruncation S Q *
      ∏ p ∈ S, p ^ (padicValNat p Q - supportThreshold S p) := by
  conv_lhs => rw [← prod_pow_padicValNat_eq_self hS hsupp]
  unfold sTruncation
  rw [← Finset.prod_mul_distrib]
  apply Finset.prod_congr rfl
  intro p _
  rw [← pow_add]
  let a := padicValNat p Q
  let b := supportThreshold S p
  have hab : a = min a b + (a - b) := by omega
  exact congrArg (p ^ ·) hab

theorem sTruncation_pos {S : Finset ℕ} (hS : ∀ p ∈ S, p.Prime)
    (N : ℕ) : 0 < sTruncation S N := by
  unfold sTruncation
  apply Finset.prod_pos
  intro p hp
  exact pow_pos (hS p hp).pos _

private theorem prod_odd {S : Finset ℕ} (f : ℕ → ℕ)
    (hf : ∀ p ∈ S, Odd (f p)) : Odd (∏ p ∈ S, f p) := by
  classical
  induction S using Finset.induction_on with
  | empty => exact odd_one
  | @insert p s hp_not_mem ih =>
      rw [Finset.prod_insert hp_not_mem]
      exact Odd.mul (hf p (Finset.mem_insert_self p s))
        (ih (fun q hq => hf q (Finset.mem_insert_of_mem hq)))

theorem sTruncation_odd {S : Finset ℕ} (hodd : ∀ p ∈ S, Odd p)
    (N : ℕ) : Odd (sTruncation S N) :=
  prod_odd _ (fun p hp => Odd.pow (hodd p hp))

theorem sTruncation_dvd {S : Finset ℕ} (hS : ∀ p ∈ S, p.Prime)
    {Q : ℕ} (hsupp : IsSupportedOn S Q) : sTruncation S Q ∣ Q :=
  ⟨∏ p ∈ S, p ^ (padicValNat p Q - supportThreshold S p),
    eq_sTruncation_mul_quotient hS hsupp⟩

theorem div_sTruncation_eq_prod {S : Finset ℕ}
    (hS : ∀ p ∈ S, p.Prime) {Q : ℕ} (hsupp : IsSupportedOn S Q) :
    Q / sTruncation S Q =
      ∏ p ∈ S, p ^ (padicValNat p Q - supportThreshold S p) := by
  have hpos := sTruncation_pos hS Q
  have heq := eq_sTruncation_mul_quotient hS hsupp
  calc
    Q / sTruncation S Q =
        (sTruncation S Q *
          ∏ p ∈ S, p ^ (padicValNat p Q - supportThreshold S p)) /
          sTruncation S Q := by rw [← heq]
    _ = ∏ p ∈ S, p ^ (padicValNat p Q - supportThreshold S p) :=
      Nat.mul_div_right _ hpos

/-- Universal divisibility property of `ord_M(2)` for a product of prime
powers `M = ∏_{p ∈ S} p^(u p)`. -/
private theorem orderOf_two_prod_prime_pow_dvd_iff {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    (u : ℕ → ℕ) (r : ℕ) :
    orderOf (2 : ZMod (∏ p ∈ S, p ^ u p)) ∣ r ↔
      ∀ p ∈ S, 0 < u p →
        ordTwoMod p * p ^ (u p - wieferichDepth p) ∣ r := by
  rw [orderOf_dvd_iff_pow_eq_one, zmod_two_pow_eq_one_iff]
  constructor
  · intro hdvd p hp hu_pos
    have hp_dvd : p ^ u p ∣ ∏ q ∈ S, q ^ u q :=
      Finset.dvd_prod_of_mem (fun q => q ^ u q) hp
    have hpow_one : (2 : ZMod (p ^ u p)) ^ r = 1 :=
      (zmod_two_pow_eq_one_iff (p ^ u p) r).mpr (hp_dvd.trans hdvd)
    have hord_dvd : orderOf (2 : ZMod (p ^ u p)) ∣ r :=
      (orderOf_dvd_iff_pow_eq_one).mpr hpow_one
    rwa [orderOf_two_mod_prime_pow (hS_prime p hp) (hS_odd p hp) hu_pos]
      at hord_dvd
  · intro hall
    apply prod_prime_pow_dvd hS_prime u
    intro p hp
    by_cases hu : u p = 0
    · rw [hu, pow_zero]
      exact one_dvd _
    · have hu_pos : 0 < u p := Nat.pos_of_ne_zero hu
      have hord_dvd : orderOf (2 : ZMod (p ^ u p)) ∣ r := by
        rw [orderOf_two_mod_prime_pow (hS_prime p hp) (hS_odd p hp) hu_pos]
        exact hall p hp hu_pos
      exact (zmod_two_pow_eq_one_iff (p ^ u p) r).mp
        ((orderOf_dvd_iff_pow_eq_one).mp hord_dvd)

private theorem coprime_prime_ordTwoMod {p : ℕ} (hp : p.Prime)
    (hodd : Odd p) : Nat.Coprime p (ordTwoMod p) := by
  have : Fact p.Prime := ⟨hp⟩
  have hp_not_two : p ≠ 2 := fun he =>
    (Nat.not_even_iff_odd.mpr hodd) (he ▸ ⟨1, by decide⟩)
  have ha0 : (2 : ZMod p) ≠ 0 := fun he =>
    hp_not_two ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp
      ((ZMod.natCast_eq_zero_iff 2 p).mp he))
  have hh_pos : 0 < ordTwoMod p := ordTwoMod_pos hp hodd
  have hle : ordTwoMod p ≤ p - 1 :=
    Nat.le_of_dvd (by have := hp.one_lt; omega)
      (ZMod.orderOf_dvd_card_sub_one ha0)
  exact (hp.coprime_iff_not_dvd).mpr
    (Nat.not_dvd_of_pos_of_lt hh_pos (by have := hp.one_lt; omega))

private theorem dvd_div_mul_prime_pow_of_padicValNat_le {p a k H : ℕ}
    (hp : p.Prime) (ha : 0 < a) (hle : padicValNat p a ≤ k)
    (hdvd : a ∣ H) :
    a ∣ (H / p ^ padicValNat p H) * p ^ k := by
  have : Fact p.Prime := ⟨hp⟩
  let v := padicValNat p a
  obtain ⟨a', ha'⟩ := (pow_padicValNat_dvd : p ^ v ∣ a)
  have hp_ndvd_a' : ¬p ∣ a' := by
    rintro ⟨c, rfl⟩
    have hmul : p ^ (v + 1) ∣ a := ⟨c, by rw [ha', pow_succ]; ring⟩
    have hle' := (padicValNat_dvd_iff_le_of_ne_one hp.ne_one ha.ne').mp hmul
    omega
  have hH_eq : (H / p ^ padicValNat p H) * p ^ padicValNat p H = H :=
    Nat.div_mul_cancel pow_padicValNat_dvd
  have hcop : Nat.Coprime a' (p ^ padicValNat p H) :=
    ((hp.coprime_iff_not_dvd).mpr hp_ndvd_a').symm.pow_right _
  have ha'_dvd_B : a' ∣ H / p ^ padicValNat p H :=
    hcop.dvd_of_dvd_mul_right
      (hH_eq.symm ▸ (show a' ∣ a from ⟨p ^ v, by rw [ha', mul_comm]⟩).trans hdvd)
  rw [ha', mul_comm (p ^ v) a']
  exact mul_dvd_mul ha'_dvd_B (pow_dvd_pow p hle)

/-- For any `Q` and `p ∈ S`, the `p`-adic valuation of `ord_{Q^♭}(2)` is at
most `a_p(S) = crossOrderValuation S p`. -/
theorem padicValNat_orderOf_sTruncation_le {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {Q p : ℕ} (hp : p ∈ S) :
    padicValNat p (orderOf (2 : ZMod (sTruncation S Q))) ≤
      crossOrderValuation S p := by
  let uFlat : ℕ → ℕ := fun q => min (padicValNat q Q) (supportThreshold S q)
  let QFlat := sTruncation S Q
  let HFlat := orderOf (2 : ZMod QFlat)
  have hp_prime : p.Prime := hS_prime p hp
  have hp_odd : Odd p := hS_odd p hp
  have : Fact p.Prime := ⟨hp_prime⟩
  have hHFlat_iff (r : ℕ) :
      HFlat ∣ r ↔ ∀ q ∈ S, 0 < uFlat q →
        ordTwoMod q * q ^ (uFlat q - wieferichDepth q) ∣ r :=
    orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd uFlat r
  have hHFlat_pos : 0 < HFlat := by
    have : NeZero QFlat := ⟨(sTruncation_pos hS_prime Q).ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 QFlat).mpr
      (Nat.coprime_two_left.mpr (sTruncation_odd hS_odd Q))).isOfFinOrder.orderOf_pos
  let KFlat := HFlat / p ^ padicValNat p HFlat
  have hKFlat_mul : KFlat * p ^ padicValNat p HFlat = HFlat :=
    Nat.div_mul_cancel pow_padicValNat_dvd
  have hKFlat_pos : 0 < KFlat :=
    Nat.div_pos (Nat.le_of_dvd hHFlat_pos pow_padicValNat_dvd)
      (pow_pos hp_prime.pos _)
  have hHFlat_dvd_R : HFlat ∣ KFlat * p ^ crossOrderValuation S p := by
    rw [hHFlat_iff]
    intro q hq huFlat_q
    have hq_prime : q.Prime := hS_prime q hq
    have hq_odd : Odd q := hS_odd q hq
    have hdvd_HFlat_q :
        ordTwoMod q * q ^ (uFlat q - wieferichDepth q) ∣ HFlat :=
      (hHFlat_iff HFlat).mp (dvd_refl HFlat) q hq huFlat_q
    have hdvd_orig :
        ordTwoMod q * q ^ (uFlat q - wieferichDepth q) ∣
          KFlat * p ^ padicValNat p HFlat := by
      rwa [hKFlat_mul]
    by_cases hqp : q = p
    · subst q
      have hle_sub :
          uFlat p - wieferichDepth p ≤ crossOrderValuation S p := by
        dsimp [uFlat]
        unfold supportThreshold
        omega
      have hcop_hp :
          Nat.Coprime (ordTwoMod p) (p ^ padicValNat p HFlat) :=
        (coprime_prime_ordTwoMod hp_prime hp_odd).symm.pow_right _
      have hhp_dvd_KFlat : ordTwoMod p ∣ KFlat :=
        hcop_hp.dvd_of_dvd_mul_right
          ((dvd_mul_right (ordTwoMod p) _).trans hdvd_orig)
      exact mul_dvd_mul hhp_dvd_KFlat (pow_dvd_pow p hle_sub)
    · have hcop_qp :
          Nat.Coprime (q ^ (uFlat q - wieferichDepth q))
            (p ^ padicValNat p HFlat) :=
        ((Nat.coprime_primes hq_prime hp_prime).mpr hqp).pow _ _
      have hqpow_dvd_KFlat :
          q ^ (uFlat q - wieferichDepth q) ∣ KFlat :=
        hcop_qp.dvd_of_dvd_mul_right
          ((dvd_mul_left _ (ordTwoMod q)).trans hdvd_orig)
      have hhq_dvd :
          ordTwoMod q ∣ KFlat * p ^ crossOrderValuation S p :=
        dvd_div_mul_prime_pow_of_padicValNat_le hp_prime
          (ordTwoMod_pos hq_prime hq_odd)
          (le_crossOrderValuation hq)
          ((dvd_mul_right (ordTwoMod q) _).trans hdvd_HFlat_q)
      have hcop_q_hq :
          Nat.Coprime (ordTwoMod q)
            (q ^ (uFlat q - wieferichDepth q)) :=
        (coprime_prime_ordTwoMod hq_prime hq_odd).symm.pow_right _
      exact hcop_q_hq.mul_dvd_of_dvd_of_dvd hhq_dvd
        (hqpow_dvd_KFlat.trans (dvd_mul_right KFlat _))
  have hp_pow_dvd :
      p ^ padicValNat p HFlat ∣ p ^ crossOrderValuation S p := by
    rw [← hKFlat_mul] at hHFlat_dvd_R
    exact (mul_dvd_mul_iff_left hKFlat_pos.ne').mp hHFlat_dvd_R
  exact (Nat.pow_dvd_pow_iff_le_right hp_prime.one_lt).mp hp_pow_dvd

/-- Lemma 4.19 (`orderGrowthTruncation`) of `finite_fields.tex`:
if `S` is a finite set of odd primes, `Q` is supported on `S`,
`Q^♭ = sTruncation S Q`, and `m = Q / Q^♭`, then
`ord_Q(2) = m * ord_{Q^♭}(2)`. -/
theorem orderOf_two_eq_div_sTruncation_mul {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {Q : ℕ} (hsupp : IsSupportedOn S Q) :
    orderOf (2 : ZMod Q) =
      (Q / sTruncation S Q) * orderOf (2 : ZMod (sTruncation S Q)) := by
  let u : ℕ → ℕ := fun p => padicValNat p Q
  let uFlat : ℕ → ℕ := fun p => min (u p) (supportThreshold S p)
  let QFlat := sTruncation S Q
  let m := Q / QFlat
  let H := orderOf (2 : ZMod Q)
  let HFlat := orderOf (2 : ZMod QFlat)
  have hQ_prod : ∏ p ∈ S, p ^ u p = Q :=
    prod_pow_padicValNat_eq_self hS_prime hsupp
  have hm_prod : m = ∏ p ∈ S, p ^ (u p - supportThreshold S p) :=
    div_sTruncation_eq_prod hS_prime hsupp
  have hH_iff (r : ℕ) :
      H ∣ r ↔ ∀ p ∈ S, 0 < u p →
        ordTwoMod p * p ^ (u p - wieferichDepth p) ∣ r := by
    change orderOf (2 : ZMod Q) ∣ r ↔ _
    rw [← orderOf_two_zmod_congr hQ_prod]
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd u r
  have hHFlat_iff (r : ℕ) :
      HFlat ∣ r ↔ ∀ p ∈ S, 0 < uFlat p →
        ordTwoMod p * p ^ (uFlat p - wieferichDepth p) ∣ r :=
    orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd uFlat r
  have hH_dvd_mHFlat : H ∣ m * HFlat := by
    rw [hH_iff]
    intro p hp hu_pos
    have hc_pos : 1 ≤ supportThreshold S p :=
      (one_le_wieferichDepth (hS_prime p hp) (hS_odd p hp)).trans
        (wieferichDepth_le_supportThreshold S p)
    have huFlat_pos : 0 < uFlat p := by dsimp [uFlat]; omega
    have hdvd_HFlat :
        ordTwoMod p * p ^ (uFlat p - wieferichDepth p) ∣ HFlat :=
      (hHFlat_iff HFlat).mp (dvd_refl HFlat) p hp huFlat_pos
    have hdvd_m : p ^ (u p - supportThreshold S p) ∣ m := by
      rw [hm_prod]
      exact Finset.dvd_prod_of_mem
        (fun q => q ^ (u q - supportThreshold S q)) hp
    have hmul_dvd := mul_dvd_mul hdvd_m hdvd_HFlat
    have hexp :
        (u p - supportThreshold S p) + (uFlat p - wieferichDepth p) =
          u p - wieferichDepth p := by
      have hle := wieferichDepth_le_supportThreshold S p
      dsimp [uFlat]
      omega
    have hrew :
        p ^ (u p - supportThreshold S p) *
          (ordTwoMod p * p ^ (uFlat p - wieferichDepth p)) =
          ordTwoMod p * p ^ (u p - wieferichDepth p) := by
      calc
        p ^ (u p - supportThreshold S p) *
            (ordTwoMod p * p ^ (uFlat p - wieferichDepth p)) =
            ordTwoMod p *
              (p ^ (u p - supportThreshold S p) *
                p ^ (uFlat p - wieferichDepth p)) := by ring
        _ = ordTwoMod p * p ^ (u p - wieferichDepth p) := by
          rw [← pow_add, hexp]
    rwa [hrew] at hmul_dvd
  have hHFlat_pos : 0 < HFlat := by
    have : NeZero QFlat := ⟨(sTruncation_pos hS_prime Q).ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 QFlat).mpr
      (Nat.coprime_two_left.mpr (sTruncation_odd hS_odd Q))).isOfFinOrder.orderOf_pos
  have hH_pos : 0 < H := by
    have hQ_odd : Odd Q := by
      rw [← hQ_prod]
      exact prod_odd _ (fun p hp => Odd.pow (hS_odd p hp))
    have : NeZero Q := ⟨hsupp.1.ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 Q).mpr
      (Nat.coprime_two_left.mpr hQ_odd)).isOfFinOrder.orderOf_pos
  have hHFlat_dvd_H : HFlat ∣ H := by
    rw [hHFlat_iff]
    intro p hp huFlat_pos
    have hu_pos : 0 < u p := by dsimp [uFlat] at huFlat_pos; omega
    have hdvd := (hH_iff H).mp (dvd_refl H) p hp hu_pos
    exact (mul_dvd_mul_left (ordTwoMod p)
      (pow_dvd_pow p (by dsimp [uFlat]; omega))).trans hdvd
  obtain ⟨d, hd_eq⟩ := hHFlat_dvd_H
  have hm_dvd_d : m ∣ d := by
    rw [hm_prod]
    apply prod_prime_pow_dvd hS_prime
    intro p hp
    by_cases hle : u p ≤ supportThreshold S p
    · rw [show u p - supportThreshold S p = 0 by omega, pow_zero]
      exact one_dvd d
    · have hp_prime : p.Prime := hS_prime p hp
      have : Fact p.Prime := ⟨hp_prime⟩
      have hv_HFlat : padicValNat p HFlat ≤ crossOrderValuation S p :=
        padicValNat_orderOf_sTruncation_le hS_prime hS_odd hp
      have hdvd_H : p ^ (u p - wieferichDepth p) ∣ H :=
        (dvd_mul_left _ (ordTwoMod p)).trans
          ((hH_iff H).mp (dvd_refl H) p hp (by omega))
      have hv_H : u p - wieferichDepth p ≤ padicValNat p H :=
        (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hH_pos.ne').mp hdvd_H
      have hd_pos : 0 < d := by
        by_contra hd0
        have : d = 0 := by omega
        rw [this, mul_zero] at hd_eq
        omega
      have hv_prod :
          padicValNat p H = padicValNat p HFlat + padicValNat p d := by
        rw [hd_eq]
        exact padicValNat.mul hHFlat_pos.ne' hd_pos.ne'
      have hv_d : u p - supportThreshold S p ≤ padicValNat p d := by
        unfold supportThreshold
        omega
      exact (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hd_pos.ne').mpr hv_d
  have hmHFlat_dvd_H : m * HFlat ∣ H := by
    rw [hd_eq, mul_comm HFlat d]
    exact mul_dvd_mul_right hm_dvd_d HFlat
  exact Nat.dvd_antisymm hH_dvd_mHFlat hmHFlat_dvd_H

private theorem padicValNat_prod_prime_pow {S : Finset ℕ}
    (hS : ∀ q ∈ S, q.Prime) (e : ℕ → ℕ) {p : ℕ} (hp : p ∈ S) :
    padicValNat p (∏ q ∈ S, q ^ e q) = e p := by
  classical
  have : Fact (p.Prime) := ⟨hS p hp⟩
  rw [← Finset.mul_prod_erase S (fun q => q ^ e q) hp]
  have hp_pos : 0 < p ^ e p := pow_pos (hS p hp).pos _
  have hrest_pos : 0 < ∏ q ∈ S.erase p, q ^ e q :=
    Finset.prod_pos (fun q hq =>
      pow_pos (hS q (Finset.mem_of_mem_erase hq)).pos _)
  have hcop : Nat.Coprime p (∏ q ∈ S.erase p, q ^ e q) := by
    apply Nat.Coprime.prod_right
    intro q hq
    have hne : p ≠ q := (Finset.ne_of_mem_erase hq).symm
    have hq_prime : q.Prime := hS q (Finset.mem_of_mem_erase hq)
    exact ((Nat.coprime_primes (hS p hp) hq_prime).mpr hne).pow_right (e q)
  have hndvd : ¬p ∣ ∏ q ∈ S.erase p, q ^ e q :=
    (hS p hp).coprime_iff_not_dvd.mp hcop
  rw [padicValNat.mul hp_pos.ne' hrest_pos.ne', padicValNat.prime_pow,
    padicValNat.eq_zero_of_not_dvd hndvd, add_zero]

/-- For any `Q` supported on `S` and `p ∈ S`, the `p`-adic valuation of
`ord_Q(2)` is bounded above by `(v_p(Q) - C_p(S)) + a_p(S)`, and bounded
below by `v_p(Q) - c_p` whenever `v_p(Q) > 0`. -/
theorem padicValNat_orderOf_two_bounds {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {Q p : ℕ} (hsupp : IsSupportedOn S Q) (hp : p ∈ S) :
    padicValNat p (orderOf (2 : ZMod Q)) ≤
        (padicValNat p Q - supportThreshold S p) +
          crossOrderValuation S p ∧
      (0 < padicValNat p Q →
        padicValNat p Q - wieferichDepth p ≤
          padicValNat p (orderOf (2 : ZMod Q))) := by
  let u : ℕ → ℕ := fun q => padicValNat q Q
  let QFlat := sTruncation S Q
  let H := orderOf (2 : ZMod Q)
  let HFlat := orderOf (2 : ZMod QFlat)
  have hp_prime : p.Prime := hS_prime p hp
  have : Fact p.Prime := ⟨hp_prime⟩
  have hQ_prod : ∏ q ∈ S, q ^ u q = Q :=
    prod_pow_padicValNat_eq_self hS_prime hsupp
  have hH_iff (r : ℕ) :
      H ∣ r ↔ ∀ q ∈ S, 0 < u q →
        ordTwoMod q * q ^ (u q - wieferichDepth q) ∣ r := by
    change orderOf (2 : ZMod Q) ∣ r ↔ _
    rw [← orderOf_two_zmod_congr hQ_prod]
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd u r
  have hHFlat_pos : 0 < HFlat := by
    have : NeZero QFlat := ⟨(sTruncation_pos hS_prime Q).ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 QFlat).mpr
      (Nat.coprime_two_left.mpr (sTruncation_odd hS_odd Q))).isOfFinOrder.orderOf_pos
  have hH_pos : 0 < H := by
    have hQ_odd : Odd Q := by
      rw [← hQ_prod]
      exact prod_odd _ (fun q hq => Odd.pow (hS_odd q hq))
    have : NeZero Q := ⟨hsupp.1.ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 Q).mpr
      (Nat.coprime_two_left.mpr hQ_odd)).isOfFinOrder.orderOf_pos
  have hv_HFlat : padicValNat p HFlat ≤ crossOrderValuation S p :=
    padicValNat_orderOf_sTruncation_le hS_prime hS_odd hp
  have hord_eq : H = (Q / QFlat) * HFlat :=
    orderOf_two_eq_div_sTruncation_mul hS_prime hS_odd hsupp
  have hm_pos : 0 < Q / QFlat := by
    rw [div_sTruncation_eq_prod hS_prime hsupp]
    exact Finset.prod_pos (fun q hq => pow_pos (hS_prime q hq).pos _)
  have hv_m :
      padicValNat p (Q / QFlat) = u p - supportThreshold S p := by
    rw [div_sTruncation_eq_prod hS_prime hsupp]
    exact padicValNat_prod_prime_pow hS_prime
      (fun q => u q - supportThreshold S q) hp
  have hv_H_eq :
      padicValNat p H = (u p - supportThreshold S p) + padicValNat p HFlat := by
    rw [hord_eq, padicValNat.mul hm_pos.ne' hHFlat_pos.ne', hv_m]
  constructor
  · change padicValNat p H ≤ (u p - supportThreshold S p) + crossOrderValuation S p
    omega
  · intro hu_pos
    have hdvd_H : p ^ (u p - wieferichDepth p) ∣ H :=
      (dvd_mul_left _ (ordTwoMod p)).trans
        ((hH_iff H).mp (dvd_refl H) p hp hu_pos)
    exact (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hH_pos.ne').mp
      hdvd_H

/-- For any odd `M > 1` and odd prime `p`, the `p`-adic valuation of the
signed order `ρ_2(M)` equals that of `ord_M(2)`. -/
theorem padicValNat_signedOrder_eq_orderOf {p M : ℕ}
    (hp : p.Prime) (hp_odd : Odd p) (hM : 1 < M) (hM_odd : Odd M) :
    padicValNat p (signedOrder 2 M (Nat.coprime_two_left.mpr hM_odd)) =
      padicValNat p (orderOf (2 : ZMod M)) := by
  have : Fact p.Prime := ⟨hp⟩
  have : NeZero M := ⟨by omega⟩
  let hcop := Nat.coprime_two_left.mpr hM_odd
  let ρ := signedOrder 2 M hcop
  let H := orderOf (2 : ZMod M)
  have hρ_pos : 0 < ρ := (signedOrder_spec 2 M hcop).1
  have hH_pos : 0 < H :=
    ((ZMod.isUnit_iff_coprime 2 M).mpr hcop).isOfFinOrder.orderOf_pos
  obtain ⟨hρ_dvd_H, hH_dvd_two_ρ⟩ :=
    signedOrder_dvd_orderOf_and_dvd_two_mul 2 M hcop
  have hp_ne_two : p ≠ 2 := fun he =>
    (Nat.not_even_iff_odd.mpr hp_odd) (he ▸ ⟨1, by decide⟩)
  have hv2 : padicValNat p 2 = 0 :=
    padicValNat.eq_zero_of_not_dvd (fun hdvd =>
      hp_ne_two ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp hdvd))
  have hle1 : padicValNat p ρ ≤ padicValNat p H :=
    (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hH_pos.ne').mp
      (pow_padicValNat_dvd.trans hρ_dvd_H)
  have hle2 : padicValNat p H ≤ padicValNat p ρ := by
    have hd : p ^ padicValNat p H ∣ 2 * ρ :=
      pow_padicValNat_dvd.trans hH_dvd_two_ρ
    have hle_mul :=
      (padicValNat_dvd_iff_le_of_ne_one hp.ne_one (by omega : 2 * ρ ≠ 0)).mp hd
    rwa [padicValNat.mul (by decide) hρ_pos.ne', hv2, zero_add] at hle_mul
  exact le_antisymm hle1 hle2

private theorem isSupportedOn_of_dvd {S : Finset ℕ} {M N : ℕ}
    (hM_pos : 0 < M) (hdvd : M ∣ N) (hsupp : IsSupportedOn S N) :
    IsSupportedOn S M :=
  ⟨hM_pos, fun p hp hpM => hsupp.2 p hp (hpM.trans hdvd)⟩

private theorem not_five_term_of_val_gt_supportThreshold {K : Type*}
    [Field K] [CharP K 2] {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {M L p : ℕ} (hM_supp : IsSupportedOn S M) (hL_supp : IsSupportedOn S L)
    (hM_odd : Odd M) (hL_odd : Odd L) (hp : p ∈ S)
    (hgtM : supportThreshold S p < padicValNat p M)
    (hjℓ : padicValNat p M = padicValNat p L)
    {ζ η : K} (hζ : orderOf ζ = M) (hη : orderOf η = L)
    (hrel : (ζ + ζ⁻¹) + 1 = η + η⁻¹) : False := by
  have hp_prime : p.Prime := hS_prime p hp
  have hp_odd : Odd p := hS_odd p hp
  have : Fact p.Prime := ⟨hp_prime⟩
  have hM_pos : 0 < M := hM_supp.1
  have hL_pos : 0 < L := hL_supp.1
  obtain ⟨_, hlo_M⟩ :=
    padicValNat_orderOf_two_bounds hS_prime hS_odd hM_supp hp
  obtain ⟨_, hlo_L⟩ :=
    padicValNat_orderOf_two_bounds hS_prime hS_odd hL_supp hp
  have hc_pos : 1 ≤ wieferichDepth p :=
    one_le_wieferichDepth hp_prime hp_odd
  have hC_def :
      supportThreshold S p = wieferichDepth p + crossOrderValuation S p :=
    rfl
  let j := padicValNat p M
  change supportThreshold S p < j at hgtM
  have hj2 : 2 ≤ j := by omega
  have hpj_dvd_M : p ^ j ∣ M := pow_padicValNat_dvd
  have hpj_dvd_L : p ^ j ∣ L := by
    dsimp [j]
    rw [hjℓ]
    exact pow_padicValNat_dvd
  have hp_dvd_M : p ∣ M := (dvd_pow_self p (by omega : j ≠ 0)).trans hpj_dvd_M
  have hp_dvd_L : p ∣ L := (dvd_pow_self p (by omega : j ≠ 0)).trans hpj_dvd_L
  have hMp_mul : M / p * p = M := Nat.div_mul_cancel hp_dvd_M
  have hLp_mul : L / p * p = L := Nat.div_mul_cancel hp_dvd_L
  have hMp_pos : 0 < M / p :=
    Nat.div_pos (Nat.le_of_dvd hM_pos hp_dvd_M) hp_prime.pos
  have hLp_pos : 0 < L / p :=
    Nat.div_pos (Nat.le_of_dvd hL_pos hp_dvd_L) hp_prime.pos
  have hLpj_pos : 0 < L / p ^ j :=
    Nat.div_pos (Nat.le_of_dvd hL_pos hpj_dvd_L) (pow_pos hp_prime.pos j)
  have hpj1_dvd_Mp : p ^ (j - 1) ∣ M / p := by
    rw [Nat.dvd_div_iff_mul_dvd hp_dvd_M, mul_comm, ← pow_succ,
      show j - 1 + 1 = j by omega]
    exact hpj_dvd_M
  have hpj1_dvd_Lp : p ^ (j - 1) ∣ L / p := by
    rw [Nat.dvd_div_iff_mul_dvd hp_dvd_L, mul_comm, ← pow_succ,
      show j - 1 + 1 = j by omega]
    exact hpj_dvd_L
  have hp_dvd_Mp : p ∣ M / p :=
    (dvd_pow_self p (by omega : j - 1 ≠ 0)).trans hpj1_dvd_Mp
  have hp_dvd_Lp : p ∣ L / p :=
    (dvd_pow_self p (by omega : j - 1 ≠ 0)).trans hpj1_dvd_Lp
  have hLp_eq : L / p = p ^ (j - 1) * (L / p ^ j) := by
    have hj_pow : p ^ j = p * p ^ (j - 1) := by
      rw [mul_comm, ← pow_succ, show j - 1 + 1 = j by omega]
    rw [hj_pow, ← Nat.div_div_eq_div_mul, mul_comm,
      Nat.div_mul_cancel hpj1_dvd_Lp]
  let Q' := (M / p) * (L / p ^ j)
  have hQ'_pos : 0 < Q' := mul_pos hMp_pos hLpj_pos
  have hQ'_supp : IsSupportedOn S Q' := by
    refine ⟨hQ'_pos, fun q hq hqQ' => ?_⟩
    rcases hq.dvd_mul.mp hqQ' with hqMp | hqLpj
    · exact hM_supp.2 q hq (hqMp.trans ⟨p, hMp_mul.symm⟩)
    · exact hL_supp.2 q hq
        (hqLpj.trans ⟨p ^ j, (Nat.div_mul_cancel hpj_dvd_L).symm⟩)
  have hv_Mp : padicValNat p (M / p) = j - 1 := by
    have h : padicValNat p (M / p * p) =
        padicValNat p (M / p) + padicValNat p p :=
      padicValNat.mul hMp_pos.ne' hp_prime.pos.ne'
    rw [hMp_mul, padicValNat.self hp_prime.one_lt] at h
    change j = padicValNat p (M / p) + 1 at h
    omega
  have hv_Lpj : padicValNat p (L / p ^ j) = 0 := by
    have h : padicValNat p (L / p ^ j * p ^ j) =
        padicValNat p (L / p ^ j) + padicValNat p (p ^ j) :=
      padicValNat.mul hLpj_pos.ne' (pow_pos hp_prime.pos j).ne'
    rw [Nat.div_mul_cancel hpj_dvd_L, padicValNat.prime_pow, ← hjℓ] at h
    change j = padicValNat p (L / p ^ j) + j at h
    omega
  have hv_Q' : padicValNat p Q' = j - 1 := by
    dsimp [Q']
    rw [padicValNat.mul hMp_pos.ne' hLpj_pos.ne', hv_Mp, hv_Lpj, add_zero]
  let H := orderOf (2 : ZMod Q')
  have hQ'_dvd_two_H : Q' ∣ 2 ^ H - 1 :=
    (zmod_two_pow_eq_one_iff Q' H).mp (pow_orderOf_eq_one _)
  have hMp_dvd_two_H : M / p ∣ 2 ^ H - 1 :=
    (dvd_mul_right (M / p) (L / p ^ j)).trans hQ'_dvd_two_H
  have hLp_dvd_two_H : L / p ∣ 2 ^ H - 1 := by
    refine (?_ : L / p ∣ Q').trans hQ'_dvd_two_H
    rw [hLp_eq]
    exact mul_dvd_mul hpj1_dvd_Mp (dvd_refl _)
  obtain ⟨hhi_Q', _⟩ :=
    padicValNat_orderOf_two_bounds hS_prime hS_odd hQ'_supp hp
  rw [hv_Q'] at hhi_Q'
  change padicValNat p H ≤
    (j - 1 - supportThreshold S p) + crossOrderValuation S p at hhi_Q'
  have hH_pos : 0 < H := by
    have hQ'_odd : Odd Q' :=
      Odd.mul (Odd.of_dvd_nat hM_odd ⟨p, hMp_mul.symm⟩)
        (Odd.of_dvd_nat hL_odd ⟨p ^ j, (Nat.div_mul_cancel hpj_dvd_L).symm⟩)
    have : NeZero Q' := ⟨hQ'_pos.ne'⟩
    exact ((ZMod.isUnit_iff_coprime 2 Q').mpr
      (Nat.coprime_two_left.mpr hQ'_odd)).isOfFinOrder.orderOf_pos
  have hM_ndvd_two_H : ¬M ∣ 2 ^ H - 1 := by
    intro hdvd
    have hord_dvd : orderOf (2 : ZMod M) ∣ H :=
      (orderOf_dvd_iff_pow_eq_one).mpr
        ((zmod_two_pow_eq_one_iff M H).mpr hdvd)
    have hv_le : padicValNat p (orderOf (2 : ZMod M)) ≤ padicValNat p H :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hH_pos.ne').mp
        (pow_padicValNat_dvd.trans hord_dvd)
    have hloM' : j - wieferichDepth p ≤ padicValNat p (orderOf (2 : ZMod M)) :=
      hlo_M (by change 0 < j; omega)
    omega
  have hL_ndvd_two_H : ¬L ∣ 2 ^ H - 1 := by
    intro hdvd
    have hord_dvd : orderOf (2 : ZMod L) ∣ H :=
      (orderOf_dvd_iff_pow_eq_one).mpr
        ((zmod_two_pow_eq_one_iff L H).mpr hdvd)
    have hv_le : padicValNat p (orderOf (2 : ZMod L)) ≤ padicValNat p H :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hH_pos.ne').mp
        (pow_padicValNat_dvd.trans hord_dvd)
    have hloL' : j - wieferichDepth p ≤ padicValNat p (orderOf (2 : ZMod L)) := by
      dsimp [j]
      rw [hjℓ]
      exact hlo_L (by rw [← hjℓ]; change 0 < j; omega)
    omega
  exact not_five_term_of_frobenius_step hp_odd hp_dvd_Mp hMp_mul
    hMp_dvd_two_H hM_ndvd_two_H hp_dvd_Lp hLp_mul hLp_dvd_two_H
    hL_ndvd_two_H hζ hη hrel

/-- Every common root of `fib N` and `(fib N).comp (X + 1)` in an
algebraically closed field of characteristic two is already a common root
at index `sTruncation S N`. -/
theorem common_root_fib_imp_sTruncation {K : Type*}
    [Field K] [IsAlgClosed K] [CharP K 2] [Algebra (ZMod 2) K]
    {S : Finset ℕ} (hS_prime : ∀ p ∈ S, p.Prime)
    (hS_odd : ∀ p ∈ S, Odd p) {N : ℕ} (hsupp : IsSupportedOn S N)
    (a : K)
    (ha1 : eval₂ (ZMod.castHom (dvd_refl 2) K) a (fib N) = 0)
    (ha2 : eval₂ (ZMod.castHom (dvd_refl 2) K) (a + 1) (fib N) = 0) :
    eval₂ (ZMod.castHom (dvd_refl 2) K) a (fib (sTruncation S N)) = 0 ∧
      eval₂ (ZMod.castHom (dvd_refl 2) K) (a + 1)
        (fib (sTruncation S N)) = 0 := by
  have hN_odd : Odd N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hsupp]
    exact prod_odd _ (fun p hp => Odd.pow (hS_odd p hp))
  obtain ⟨ζ, η, hM_odd, hL_odd, hM_gt, hL_gt, hM_dvd_N, hL_dvd_N,
    haζ, haη, hρ_eq⟩ :=
    exists_roots_of_common_fib_root hN_odd a ha1 ha2
  let M := orderOf ζ
  let L := orderOf η
  have hM_supp : IsSupportedOn S M :=
    isSupportedOn_of_dvd (by omega) hM_dvd_N hsupp
  have hL_supp : IsSupportedOn S L :=
    isSupportedOn_of_dvd (by omega) hL_dvd_N hsupp
  have hζ1 : ζ ≠ 1 := fun h1 => by rw [orderOf_eq_one_iff.mpr h1] at hM_gt; omega
  have hη1 : η ≠ 1 := fun h1 => by rw [orderOf_eq_one_iff.mpr h1] at hL_gt; omega
  have hbound_all : ∀ p ∈ S,
      padicValNat p M ≤ supportThreshold S p ∧
        padicValNat p L ≤ supportThreshold S p := by
    intro p hp
    have hp_prime : p.Prime := hS_prime p hp
    have hp_odd : Odd p := hS_odd p hp
    obtain ⟨hhi_M, hlo_M⟩ :=
      padicValNat_orderOf_two_bounds hS_prime hS_odd hM_supp hp
    obtain ⟨hhi_L, hlo_L⟩ :=
      padicValNat_orderOf_two_bounds hS_prime hS_odd hL_supp hp
    have hv_eq :
        padicValNat p (orderOf (2 : ZMod M)) =
          padicValNat p (orderOf (2 : ZMod L)) := by
      rw [← padicValNat_signedOrder_eq_orderOf hp_prime hp_odd hM_gt hM_odd,
        ← padicValNat_signedOrder_eq_orderOf hp_prime hp_odd hL_gt hL_odd,
        hρ_eq]
    by_contra hnot
    have hgt_or :
        supportThreshold S p < padicValNat p M ∨
          supportThreshold S p < padicValNat p L := by omega
    have hc_pos : 1 ≤ wieferichDepth p :=
      one_le_wieferichDepth hp_prime hp_odd
    have hC_def :
        supportThreshold S p = wieferichDepth p + crossOrderValuation S p :=
      rfl
    have hj_eq_ℓ :
        supportThreshold S p < padicValNat p M ∧
          padicValNat p M = padicValNat p L := by
      rcases hgt_or with hgtM | hgtL
      · have hloM' := hlo_M (by omega)
        have hloL' := hlo_L (by omega)
        omega
      · have hloL' := hlo_L (by omega)
        have hloM' := hlo_M (by omega)
        omega
    exact not_five_term_of_val_gt_supportThreshold hS_prime hS_odd
      hM_supp hL_supp hM_odd hL_odd hp hj_eq_ℓ.1 hj_eq_ℓ.2
      (rfl : orderOf ζ = M) (rfl : orderOf η = L) (by rw [← haζ, ← haη])
  have hM_dvd_NFlat : M ∣ sTruncation S N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hM_supp]
    unfold sTruncation
    apply Finset.prod_dvd_prod_of_dvd
    intro p hp
    have hp_prime : p.Prime := hS_prime p hp
    have hle_N : padicValNat p M ≤ padicValNat p N :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hsupp.1.ne').mp
        (pow_padicValNat_dvd.trans hM_dvd_N)
    exact pow_dvd_pow p (le_min hle_N (hbound_all p hp).1)
  have hL_dvd_NFlat : L ∣ sTruncation S N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hL_supp]
    unfold sTruncation
    apply Finset.prod_dvd_prod_of_dvd
    intro p hp
    have hp_prime : p.Prime := hS_prime p hp
    have hle_N : padicValNat p L ≤ padicValNat p N :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hsupp.1.ne').mp
        (pow_padicValNat_dvd.trans hL_dvd_N)
    exact pow_dvd_pow p (le_min hle_N (hbound_all p hp).2)
  have hζ_NFlat : ζ ^ sTruncation S N = 1 :=
    (orderOf_dvd_iff_pow_eq_one).mp hM_dvd_NFlat
  have hη_NFlat : η ^ sTruncation S N = 1 :=
    (orderOf_dvd_iff_pow_eq_one).mp hL_dvd_NFlat
  exact ⟨(eval₂_fib_eq_zero_iff (sTruncation S N) a).mpr
      (Or.inr ⟨ζ, hζ1, hζ_NFlat, haζ⟩),
    (eval₂_fib_eq_zero_iff (sTruncation S N) (a + 1)).mpr
      (Or.inr ⟨η, hη1, hη_NFlat, haη⟩)⟩

/-- Polynomial form of Theorem 4.20 (`finiteSupportTruncation`):
for any finite set `S` of odd primes and `N` supported on `S`,
`gcdDegree (N - 1) (N - 1) = gcdDegree (N^♭ - 1) (N^♭ - 1)`. -/
theorem gcdDegree_eq_sTruncation {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {N : ℕ} (hsupp : IsSupportedOn S N) :
    GridFibonacci.gcdDegree (N - 1) (N - 1) =
      GridFibonacci.gcdDegree (sTruncation S N - 1) (sTruncation S N - 1) := by
  have hN_odd : Odd N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hsupp]
    exact prod_odd _ (fun p hp => Odd.pow (hS_odd p hp))
  exact gcdDegree_eq_of_dvd_of_common_root_imp (sTruncation_odd hS_odd N)
    hN_odd (sTruncation_dvd hS_prime hsupp)
    (common_root_fib_imp_sTruncation hS_prime hS_odd hsupp)

/-- Theorem 4.20 (`finiteSupportTruncation`) of `finite_fields.tex`:
if `S` is a finite set of odd primes and `N` is an odd positive integer
supported on `S`, then `d(N - 1) = d(N^♭ - 1)`, where `N^♭ = sTruncation S N`. -/
theorem nullitySquare_eq_sTruncation {S : Finset ℕ}
    (hS_prime : ∀ p ∈ S, p.Prime) (hS_odd : ∀ p ∈ S, Odd p)
    {N : ℕ} (hsupp : IsSupportedOn S N) :
    nullitySquare (N - 1) = nullitySquare (sTruncation S N - 1) := by
  rw [nullitySquare_eq_fibonacci_gcd_degree,
    nullitySquare_eq_fibonacci_gcd_degree]
  exact gcdDegree_eq_sTruncation hS_prime hS_odd hsupp

/-- The explicit stabilization exponent
`k₀ = max_{p ∈ S} ⌈C_p(S) / v_p(A)⌉` from Corollary 4.21 of
`finite_fields.tex`, where `S = A.primeFactors`. -/
noncomputable def eventualExponent (A : ℕ) : ℕ :=
  let S := A.primeFactors
  S.sup (fun p =>
    (supportThreshold S p + padicValNat p A - 1) / padicValNat p A)

private theorem isSupportedOn_primeFactors_pow {A : ℕ}
    (hA_pos : 0 < A) (k : ℕ) :
    IsSupportedOn A.primeFactors (A ^ k) := by
  refine ⟨pow_pos hA_pos k, fun p hp hp_dvd => ?_⟩
  exact Nat.mem_primeFactors.mpr
    ⟨hp, hp.dvd_of_dvd_pow hp_dvd, hA_pos.ne'⟩

/-- For `k ≥ eventualExponent A`, the `S`-truncation of `A^k` (with
`S = A.primeFactors`) is the fixed integer `B_S = ∏_{p ∈ S} p^(C_p(S))`. -/
theorem sTruncation_pow_eq_of_ge_eventualExponent {A k : ℕ}
    (hk : eventualExponent A ≤ k) :
    sTruncation A.primeFactors (A ^ k) =
      ∏ p ∈ A.primeFactors, p ^ supportThreshold A.primeFactors p := by
  let S := A.primeFactors
  unfold sTruncation
  apply Finset.prod_congr rfl
  intro p hp
  rcases Nat.mem_primeFactors.mp hp with ⟨hp_prime, hp_dvd, hA_ne⟩
  have : Fact p.Prime := ⟨hp_prime⟩
  have hbp_pos : 0 < padicValNat p A := by
    have hge1 : 1 ≤ padicValNat p A :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hA_ne).mp
        (by simpa using hp_dvd)
    omega
  have hk_ge :
      (supportThreshold S p + padicValNat p A - 1) / padicValNat p A ≤ k :=
    (Finset.le_sup
      (f := fun q =>
        (supportThreshold S q + padicValNat q A - 1) / padicValNat q A)
      hp).trans hk
  have hmul_ge : supportThreshold S p ≤ k * padicValNat p A := by
    let C := supportThreshold S p
    let b := padicValNat p A
    change (C + b - 1) / b ≤ k at hk_ge
    change 0 < b at hbp_pos
    have hdiv : b * ((C + b - 1) / b) + (C + b - 1) % b = C + b - 1 :=
      Nat.div_add_mod (C + b - 1) b
    have hmod : (C + b - 1) % b < b := Nat.mod_lt _ hbp_pos
    have hle_mul : b * ((C + b - 1) / b) ≤ k * b := by
      rw [Nat.mul_comm k b]
      exact Nat.mul_le_mul_left b hk_ge
    change C ≤ k * b
    omega
  have hv_pow : padicValNat p (A ^ k) = k * padicValNat p A := by
    simp [padicValNat.pow]
  rw [hv_pow, min_eq_right hmul_ge]

/-- Corollary 4.21 (`Eventual Consistency`) of `finite_fields.tex` with the
explicit threshold `k₀ = eventualExponent A`: for every odd positive integer
`A` and `k ≥ eventualExponent A`, `d(A^k - 1) = d(A^(eventualExponent A) - 1)`. -/
theorem nullitySquare_pow_eq_of_ge_eventualExponent {A k : ℕ}
    (hA_odd : Odd A) (hk : eventualExponent A ≤ k) :
    nullitySquare (A ^ k - 1) =
      nullitySquare (A ^ eventualExponent A - 1) := by
  let S := A.primeFactors
  have hA_pos : 0 < A := hA_odd.pos
  have hS_prime : ∀ p ∈ S, p.Prime := fun p hp =>
    (Nat.mem_primeFactors.mp hp).1
  have hS_odd : ∀ p ∈ S, Odd p := fun p hp =>
    Odd.of_dvd_nat hA_odd (Nat.mem_primeFactors.mp hp).2.1
  have hsupp_k : IsSupportedOn S (A ^ k) :=
    isSupportedOn_primeFactors_pow hA_pos k
  have hsupp_k0 : IsSupportedOn S (A ^ eventualExponent A) :=
    isSupportedOn_primeFactors_pow hA_pos (eventualExponent A)
  have h1 := nullitySquare_eq_sTruncation hS_prime hS_odd hsupp_k
  have h2 := nullitySquare_eq_sTruncation hS_prime hS_odd hsupp_k0
  have h3 := sTruncation_pow_eq_of_ge_eventualExponent hk
  have h4 := sTruncation_pow_eq_of_ge_eventualExponent
    (le_refl (eventualExponent A))
  dsimp [S] at h1 h2
  rw [h1, h2, h3, h4]

/-- Corollary 4.21 (`Eventual Consistency`) of `finite_fields.tex`:
for every odd positive integer `A`, there exists `k₀` such that
`d(A^k - 1) = d(A^(k₀) - 1)` for all `k ≥ k₀`. -/
theorem exists_nullitySquare_pow_stabilization (A : ℕ) (hA_odd : Odd A) :
    ∃ k₀ : ℕ, ∀ k : ℕ, k₀ ≤ k →
      nullitySquare (A ^ k - 1) = nullitySquare (A ^ k₀ - 1) :=
  ⟨eventualExponent A, fun _ hk =>
    nullitySquare_pow_eq_of_ge_eventualExponent hA_odd hk⟩

end LightsOutNumberTheory
