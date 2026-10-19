import Mathlib.Data.Nat.Factorization.Basic
import LightsOut.PrimePowerStabilization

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

private theorem zmod_two_pow_eq_one_iff_dvd (m r : ℕ) :
    (2 : ZMod m) ^ r = 1 ↔ m ∣ 2 ^ r - 1 := by
  have hpos : 1 ≤ 2 ^ r := one_le_pow₀ (by decide)
  calc
    (2 : ZMod m) ^ r = 1 ↔
        ((1 : ℕ) : ZMod m) = ((2 ^ r : ℕ) : ZMod m) := by
          simp only [Nat.cast_pow, Nat.cast_ofNat, Nat.cast_one, eq_comm]
      _ ↔ 1 ≡ 2 ^ r [MOD m] := ZMod.natCast_eq_natCast_iff 1 (2 ^ r) m
      _ ↔ m ∣ 2 ^ r - 1 := Nat.modEq_iff_dvd' hpos

private theorem ordTwoMod_pos {p : ℕ} (hp : p.Prime) (hodd : Odd p) :
    0 < ordTwoMod p := by
  unfold ordTwoMod
  have : NeZero p := ⟨hp.ne_zero⟩
  have hcop : Nat.Coprime 2 p := Nat.coprime_two_left.mpr hodd
  exact ((ZMod.isUnit_iff_coprime 2 p).mpr hcop).isOfFinOrder.orderOf_pos

private theorem one_le_wieferichDepth {p : ℕ} (hp : p.Prime) (hodd : Odd p) :
    1 ≤ wieferichDepth p := by
  unfold wieferichDepth ordTwoMod
  have hh : 0 < orderOf (2 : ZMod p) := ordTwoMod_pos hp hodd
  have hdiv : p ∣ 2 ^ orderOf (2 : ZMod p) - 1 :=
    (zmod_two_pow_eq_one_iff_dvd p _).mp (pow_orderOf_eq_one _)
  have hne : 2 ^ orderOf (2 : ZMod p) - 1 ≠ 0 := by
    have : 1 < 2 ^ orderOf (2 : ZMod p) := Nat.one_lt_pow hh.ne' (by decide)
    omega
  exact (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hne).mp
    (by simpa using hdiv)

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
  rw [orderOf_dvd_iff_pow_eq_one, zmod_two_pow_eq_one_iff_dvd]
  constructor
  · intro hdvd p hp hu_pos
    have hp_dvd : p ^ u p ∣ ∏ q ∈ S, q ^ u q :=
      Finset.dvd_prod_of_mem (fun q => q ^ u q) hp
    have hpow_one : (2 : ZMod (p ^ u p)) ^ r = 1 :=
      (zmod_two_pow_eq_one_iff_dvd (p ^ u p) r).mpr (hp_dvd.trans hdvd)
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
      exact (zmod_two_pow_eq_one_iff_dvd (p ^ u p) r).mp
        ((orderOf_dvd_iff_pow_eq_one).mp hord_dvd)

private theorem coprime_prime_ordTwoMod {p : ℕ} (hp : p.Prime)
    (hodd : Odd p) : Nat.Coprime p (ordTwoMod p) := by
  have : Fact p.Prime := ⟨hp⟩
  have hp_not_two : p ≠ 2 := by
    intro he
    subst p
    exact (Nat.not_even_iff_odd.mpr hodd) ⟨1, by decide⟩
  have ha0 : (2 : ZMod p) ≠ 0 := by
    intro he
    have h2 : p ∣ 2 := (ZMod.natCast_eq_zero_iff 2 p).mp he
    exact hp_not_two ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp h2)
  have hh_pos : 0 < ordTwoMod p := ordTwoMod_pos hp hodd
  have hdvd : ordTwoMod p ∣ p - 1 := ZMod.orderOf_dvd_card_sub_one ha0
  have hle : ordTwoMod p ≤ p - 1 :=
    Nat.le_of_dvd (by have := hp.one_lt; omega) hdvd
  have hlt : ordTwoMod p < p := by omega
  exact (hp.coprime_iff_not_dvd).mpr (Nat.not_dvd_of_pos_of_lt hh_pos hlt)

private theorem orderOf_two_congr {m n : ℕ} (h : m = n) :
    orderOf (2 : ZMod m) = orderOf (2 : ZMod n) := by
  subst h
  rfl

private theorem dvd_div_mul_prime_pow_of_padicValNat_le {p a k H : ℕ}
    (hp : p.Prime) (ha : 0 < a) (hle : padicValNat p a ≤ k)
    (hdvd : a ∣ H) :
    a ∣ (H / p ^ padicValNat p H) * p ^ k := by
  have : Fact p.Prime := ⟨hp⟩
  let v := padicValNat p a
  have hpv_dvd : p ^ v ∣ a := pow_padicValNat_dvd
  obtain ⟨a', ha'⟩ := hpv_dvd
  have ha'_pos : 0 < a' := by
    by_contra h0
    have : a' = 0 := by omega
    rw [this, mul_zero] at ha'
    omega
  have hp_ndvd_a' : ¬p ∣ a' := by
    intro hd
    obtain ⟨c, rfl⟩ := hd
    have hmul : p ^ (v + 1) ∣ a :=
      ⟨c, by rw [ha', pow_succ]; ring⟩
    have hle' := (padicValNat_dvd_iff_le_of_ne_one hp.ne_one ha.ne').mp hmul
    omega
  have hH_eq : (H / p ^ padicValNat p H) * p ^ padicValNat p H = H :=
    Nat.div_mul_cancel pow_padicValNat_dvd
  have hcop : Nat.Coprime a' (p ^ padicValNat p H) :=
    ((hp.coprime_iff_not_dvd).mpr hp_ndvd_a').symm.pow_right _
  have ha'_dvd_mul :
      a' ∣ (H / p ^ padicValNat p H) * p ^ padicValNat p H := by
    rw [hH_eq]
    exact (show a' ∣ a from ⟨p ^ v, by rw [ha', mul_comm]⟩).trans hdvd
  have ha'_dvd_B : a' ∣ H / p ^ padicValNat p H :=
    hcop.dvd_of_dvd_mul_right ha'_dvd_mul
  have hpv_dvd_pk : p ^ v ∣ p ^ k := pow_dvd_pow p hle
  rw [ha', mul_comm (p ^ v) a']
  exact mul_dvd_mul ha'_dvd_B hpv_dvd_pk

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
  have hQFlat_prod : ∏ p ∈ S, p ^ uFlat p = QFlat := rfl
  have hm_prod : m = ∏ p ∈ S, p ^ (u p - supportThreshold S p) :=
    div_sTruncation_eq_prod hS_prime hsupp
  have hH_iff (r : ℕ) :
      H ∣ r ↔ ∀ p ∈ S, 0 < u p →
        ordTwoMod p * p ^ (u p - wieferichDepth p) ∣ r := by
    change orderOf (2 : ZMod Q) ∣ r ↔ _
    rw [← orderOf_two_congr hQ_prod]
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd u r
  have hHFlat_iff (r : ℕ) :
      HFlat ∣ r ↔ ∀ p ∈ S, 0 < uFlat p →
        ordTwoMod p * p ^ (uFlat p - wieferichDepth p) ∣ r := by
    change orderOf (2 : ZMod QFlat) ∣ r ↔ _
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd uFlat r
  have hH_dvd_mHFlat : H ∣ m * HFlat := by
    rw [hH_iff]
    intro p hp hu_pos
    have hc_pos : 1 ≤ supportThreshold S p :=
      (one_le_wieferichDepth (hS_prime p hp) (hS_odd p hp)).trans
        (wieferichDepth_le_supportThreshold S p)
    have huFlat_pos : 0 < uFlat p := by
      dsimp [uFlat]
      omega
    have hdvd_HFlat :
        ordTwoMod p * p ^ (uFlat p - wieferichDepth p) ∣ HFlat :=
      (hHFlat_iff HFlat).mp (dvd_refl HFlat) p hp huFlat_pos
    have hdvd_m : p ^ (u p - supportThreshold S p) ∣ m := by
      rw [hm_prod]
      exact Finset.dvd_prod_of_mem
        (fun q => q ^ (u q - supportThreshold S q)) hp
    have hmul_dvd :
        p ^ (u p - supportThreshold S p) *
          (ordTwoMod p * p ^ (uFlat p - wieferichDepth p)) ∣ m * HFlat :=
      mul_dvd_mul hdvd_m hdvd_HFlat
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
    have hQFlat_pos : 0 < QFlat := sTruncation_pos hS_prime Q
    have hQFlat_odd : Odd QFlat := sTruncation_odd hS_odd Q
    have : NeZero QFlat := ⟨hQFlat_pos.ne'⟩
    have hcop : Nat.Coprime 2 QFlat := Nat.coprime_two_left.mpr hQFlat_odd
    exact ((ZMod.isUnit_iff_coprime 2 QFlat).mpr hcop).isOfFinOrder.orderOf_pos
  have hH_pos : 0 < H := by
    have hQ_pos : 0 < Q := hsupp.1
    have hQ_odd : Odd Q := by
      rw [← hQ_prod]
      exact prod_odd _ (fun p hp => Odd.pow (hS_odd p hp))
    have : NeZero Q := ⟨hQ_pos.ne'⟩
    have hcop : Nat.Coprime 2 Q := Nat.coprime_two_left.mpr hQ_odd
    exact ((ZMod.isUnit_iff_coprime 2 Q).mpr hcop).isOfFinOrder.orderOf_pos
  have hHFlat_dvd_H : HFlat ∣ H := by
    rw [hHFlat_iff]
    intro p hp huFlat_pos
    have hu_pos : 0 < u p := by
      dsimp [uFlat] at huFlat_pos
      omega
    have hdvd := (hH_iff H).mp (dvd_refl H) p hp hu_pos
    have hpow_dvd :
        p ^ (uFlat p - wieferichDepth p) ∣ p ^ (u p - wieferichDepth p) :=
      pow_dvd_pow p (by dsimp [uFlat]; omega)
    exact (mul_dvd_mul_left (ordTwoMod p) hpow_dvd).trans hdvd
  obtain ⟨d, hd_eq⟩ := hHFlat_dvd_H
  have hm_dvd_d : m ∣ d := by
    rw [hm_prod]
    apply prod_prime_pow_dvd hS_prime
    intro p hp
    by_cases hle : u p ≤ supportThreshold S p
    · have hsub : u p - supportThreshold S p = 0 := by omega
      rw [hsub, pow_zero]
      exact one_dvd d
    · have hgt : supportThreshold S p < u p := by omega
      have hp_prime : p.Prime := hS_prime p hp
      have hp_odd : Odd p := hS_odd p hp
      have : Fact p.Prime := ⟨hp_prime⟩
      -- Bound `padicValNat p HFlat ≤ crossOrderValuation S p`
      have hv_HFlat : padicValNat p HFlat ≤ crossOrderValuation S p := by
        let KFlat := HFlat / p ^ padicValNat p HFlat
        have hpv_dvd : p ^ padicValNat p HFlat ∣ HFlat :=
          pow_padicValNat_dvd
        have hKFlat_mul : KFlat * p ^ padicValNat p HFlat = HFlat :=
          Nat.div_mul_cancel hpv_dvd
        have hKFlat_pos : 0 < KFlat :=
          Nat.div_pos (Nat.le_of_dvd hHFlat_pos hpv_dvd)
            (pow_pos hp_prime.pos _)
        have hHFlat_dvd_R :
            HFlat ∣ KFlat * p ^ crossOrderValuation S p := by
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
            have huFlat_p : uFlat p = supportThreshold S p := by
              dsimp [uFlat]
              omega
            have hsub_p :
                uFlat p - wieferichDepth p = crossOrderValuation S p := by
              rw [huFlat_p]
              unfold supportThreshold
              omega
            rw [hsub_p] at hdvd_orig ⊢
            have hcop_hp :
                Nat.Coprime (ordTwoMod p) (p ^ padicValNat p HFlat) :=
              (coprime_prime_ordTwoMod hp_prime hp_odd).symm.pow_right _
            have hhp_dvd_KFlat : ordTwoMod p ∣ KFlat :=
              hcop_hp.dvd_of_dvd_mul_right
                ((dvd_mul_right (ordTwoMod p) _).trans hdvd_orig)
            exact mul_dvd_mul_right hhp_dvd_KFlat _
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
      have hdvd_H : p ^ (u p - wieferichDepth p) ∣ H := by
        have h := (hH_iff H).mp (dvd_refl H) p hp (by omega)
        exact (dvd_mul_left _ (ordTwoMod p)).trans h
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
  let uFlat : ℕ → ℕ := fun q => min (u q) (supportThreshold S q)
  let QFlat := sTruncation S Q
  let H := orderOf (2 : ZMod Q)
  let HFlat := orderOf (2 : ZMod QFlat)
  have hp_prime : p.Prime := hS_prime p hp
  have hp_odd : Odd p := hS_odd p hp
  have : Fact p.Prime := ⟨hp_prime⟩
  have hQ_prod : ∏ q ∈ S, q ^ u q = Q :=
    prod_pow_padicValNat_eq_self hS_prime hsupp
  have hH_iff (r : ℕ) :
      H ∣ r ↔ ∀ q ∈ S, 0 < u q →
        ordTwoMod q * q ^ (u q - wieferichDepth q) ∣ r := by
    change orderOf (2 : ZMod Q) ∣ r ↔ _
    rw [← orderOf_two_congr hQ_prod]
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd u r
  have hHFlat_iff (r : ℕ) :
      HFlat ∣ r ↔ ∀ q ∈ S, 0 < uFlat q →
        ordTwoMod q * q ^ (uFlat q - wieferichDepth q) ∣ r := by
    change orderOf (2 : ZMod QFlat) ∣ r ↔ _
    exact orderOf_two_prod_prime_pow_dvd_iff hS_prime hS_odd uFlat r
  have hHFlat_pos : 0 < HFlat := by
    have hQFlat_pos : 0 < QFlat := sTruncation_pos hS_prime Q
    have hQFlat_odd : Odd QFlat := sTruncation_odd hS_odd Q
    have : NeZero QFlat := ⟨hQFlat_pos.ne'⟩
    have hcop : Nat.Coprime 2 QFlat := Nat.coprime_two_left.mpr hQFlat_odd
    exact ((ZMod.isUnit_iff_coprime 2 QFlat).mpr hcop).isOfFinOrder.orderOf_pos
  have hH_pos : 0 < H := by
    have hQ_pos : 0 < Q := hsupp.1
    have hQ_odd : Odd Q := by
      rw [← hQ_prod]
      exact prod_odd _ (fun q hq => Odd.pow (hS_odd q hq))
    have : NeZero Q := ⟨hQ_pos.ne'⟩
    have hcop : Nat.Coprime 2 Q := Nat.coprime_two_left.mpr hQ_odd
    exact ((ZMod.isUnit_iff_coprime 2 Q).mpr hcop).isOfFinOrder.orderOf_pos
  have hv_HFlat : padicValNat p HFlat ≤ crossOrderValuation S p := by
    let KFlat := HFlat / p ^ padicValNat p HFlat
    have hpv_dvd : p ^ padicValNat p HFlat ∣ HFlat := pow_padicValNat_dvd
    have hKFlat_mul : KFlat * p ^ padicValNat p HFlat = HFlat :=
      Nat.div_mul_cancel hpv_dvd
    have hKFlat_pos : 0 < KFlat :=
      Nat.div_pos (Nat.le_of_dvd hHFlat_pos hpv_dvd) (pow_pos hp_prime.pos _)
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
  have hρ_spec : (2 : ZMod M) ^ ρ = 1 ∨ (2 : ZMod M) ^ ρ = -1 :=
    (signedOrder_spec 2 M hcop).2
  have hH_dvd_two_ρ : H ∣ 2 * ρ := by
    rw [orderOf_dvd_iff_pow_eq_one, mul_comm 2 ρ, pow_mul]
    rcases hρ_spec with h1 | hneg1
    · rw [h1, one_pow]
    · rw [hneg1, neg_one_sq]
  have hρ_dvd_H : ρ ∣ H := by
    apply Nat.dvd_of_mod_eq_zero
    by_contra hrem
    have hrem_pos : 0 < H % ρ := Nat.pos_of_ne_zero hrem
    have hrem_lt : H % ρ < ρ := Nat.mod_lt H hρ_pos
    have hdiv_mod : (2 : ZMod M) ^ (H % ρ) *
        ((2 : ZMod M) ^ ρ) ^ (H / ρ) = 1 := by
      rw [← pow_mul, ← pow_add, Nat.mod_add_div H ρ]
      exact pow_orderOf_eq_one (2 : ZMod M)
    have hq_sign :
        ((2 : ZMod M) ^ ρ) ^ (H / ρ) = 1 ∨
          ((2 : ZMod M) ^ ρ) ^ (H / ρ) = -1 := by
      rcases hρ_spec with h1 | hneg1
      · left
        rw [h1, one_pow]
      · rw [hneg1]
        exact neg_one_pow_eq_or (ZMod M) (H / ρ)
    have hrem_spec :
        (2 : ZMod M) ^ (H % ρ) = 1 ∨ (2 : ZMod M) ^ (H % ρ) = -1 := by
      rcases hq_sign with h1 | hneg1
      · rw [h1, mul_one] at hdiv_mod
        exact Or.inl hdiv_mod
      · right
        calc
          (2 : ZMod M) ^ (H % ρ) =
              (2 : ZMod M) ^ (H % ρ) * (-1) * (-1) := by ring
          _ = (2 : ZMod M) ^ (H % ρ) *
                (((2 : ZMod M) ^ ρ) ^ (H / ρ)) * (-1) := by rw [hneg1]
          _ = 1 * (-1) := by rw [hdiv_mod]
          _ = -1 := by ring
    have hle := signedOrder_le_of_pow_eq_one_or_neg_one 2 M hcop
      (H % ρ) hrem_pos hrem_spec
    exact (Nat.not_lt_of_ge hle) hrem_lt
  have hp_ne_two : p ≠ 2 := by
    intro he
    subst p
    exact (Nat.not_even_iff_odd.mpr hp_odd) ⟨1, by decide⟩
  have hv2 : padicValNat p 2 = 0 := by
    apply padicValNat.eq_zero_of_not_dvd
    intro hdvd
    exact hp_ne_two ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp hdvd)
  have hle1 : padicValNat p ρ ≤ padicValNat p H :=
    (padicValNat_dvd_iff_le_of_ne_one hp.ne_one hH_pos.ne').mp
      (pow_padicValNat_dvd.trans hρ_dvd_H)
  have hle2 : padicValNat p H ≤ padicValNat p ρ := by
    have hd : p ^ padicValNat p H ∣ 2 * ρ :=
      pow_padicValNat_dvd.trans hH_dvd_two_ρ
    have hle_mul :=
      (padicValNat_dvd_iff_le_of_ne_one hp.ne_one (by omega : 2 * ρ ≠ 0)).mp hd
    rw [padicValNat.mul (by decide) hρ_pos.ne', hv2, zero_add] at hle_mul
    exact hle_mul
  exact le_antisymm hle1 hle2

private theorem sum_frobenius_step_eq_zero_general {K : Type*} [Field K]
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
  have hω_ne_one : ω ≠ 1 := by
    intro h1
    apply hndiv_curr
    rw [← hz]
    exact (orderOf_dvd_iff_pow_eq_one).mpr h1
  have hp_dvd_two_H : p ∣ 2 ^ H - 1 := hp_dvd.trans hdiv_prev
  have hω_fix : ω ^ (2 ^ H) = ω := by
    obtain ⟨d, hd⟩ := hp_dvd_two_H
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
    have hmul_geom := geom_sum_mul ω p
    rw [hω_pow_p, sub_self] at hmul_geom
    exact (mul_eq_zero.mp hmul_geom).resolve_right (sub_ne_zero.mpr hω_ne_one)
  calc
    ∑ t ∈ Finset.range p, z ^ (2 ^ (H * t)) =
        ∑ t ∈ Finset.range p, z * ω ^ t :=
      Finset.sum_congr rfl (fun t _ => hiter t)
    _ = z * ∑ t ∈ Finset.range p, ω ^ t := (Finset.mul_sum _ _ _).symm
    _ = 0 := by rw [hgeom, mul_zero]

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
  have hp_dvd_Mp : p ∣ M / p := by
    obtain ⟨d, hd⟩ := hpj_dvd_M
    refine ⟨p ^ (j - 2) * d, ?_⟩
    apply Nat.eq_of_mul_eq_mul_right hp_prime.pos
    rw [hMp_mul, hd]
    calc
      p ^ j * d = p ^ (j - 2 + 2) * d := by
        rw [show j - 2 + 2 = j by omega]
      _ = p * (p ^ (j - 2) * d) * p := by
        rw [pow_add, pow_two]
        ring
  have hp_dvd_Lp : p ∣ L / p := by
    obtain ⟨d, hd⟩ := hpj_dvd_L
    refine ⟨p ^ (j - 2) * d, ?_⟩
    apply Nat.eq_of_mul_eq_mul_right hp_prime.pos
    rw [hLp_mul, hd]
    calc
      p ^ j * d = p ^ (j - 2 + 2) * d := by
        rw [show j - 2 + 2 = j by omega]
      _ = p * (p ^ (j - 2) * d) * p := by
        rw [pow_add, pow_two]
        ring
  have hpj1_dvd_Mp : p ^ (j - 1) ∣ M / p := by
    obtain ⟨d, hd⟩ := hpj_dvd_M
    refine ⟨d, ?_⟩
    apply Nat.eq_of_mul_eq_mul_right hp_prime.pos
    rw [hMp_mul, hd]
    calc
      p ^ j * d = p ^ (j - 1 + 1) * d := by
        rw [show j - 1 + 1 = j by omega]
      _ = p ^ (j - 1) * d * p := by
        rw [pow_succ]
        ring
  have hLp_eq : L / p = p ^ (j - 1) * (L / p ^ j) := by
    have hLpj_mul : L / p ^ j * p ^ j = L := Nat.div_mul_cancel hpj_dvd_L
    apply Nat.eq_of_mul_eq_mul_right hp_prime.pos
    conv_lhs => rw [hLp_mul, ← hLpj_mul]
    calc
      L / p ^ j * p ^ j = L / p ^ j * p ^ (j - 1 + 1) := by
        rw [show j - 1 + 1 = j by omega]
      _ = p ^ (j - 1) * (L / p ^ j) * p := by
        rw [pow_succ]
        ring
  let Q' := (M / p) * (L / p ^ j)
  have hQ'_pos : 0 < Q' := mul_pos hMp_pos hLpj_pos
  have hQ'_supp : IsSupportedOn S Q' := by
    refine ⟨hQ'_pos, fun q hq hqQ' => ?_⟩
    rcases hq.dvd_mul.mp hqQ' with hqMp | hqLpj
    · exact hM_supp.2 q hq (hqMp.trans ⟨p, hMp_mul.symm⟩)
    · have hLpj_dvd : L / p ^ j ∣ L :=
        ⟨p ^ j, (Nat.div_mul_cancel hpj_dvd_L).symm⟩
      exact hL_supp.2 q hq (hqLpj.trans hLpj_dvd)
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
  have hMp_dvd_Q' : M / p ∣ Q' := dvd_mul_right (M / p) (L / p ^ j)
  have hLp_dvd_Q' : L / p ∣ Q' := by
    rw [hLp_eq]
    exact mul_dvd_mul hpj1_dvd_Mp (dvd_refl (L / p ^ j))
  have hQ'_dvd_two_H : Q' ∣ 2 ^ H - 1 :=
    (zmod_two_pow_eq_one_iff_dvd Q' H).mp (pow_orderOf_eq_one _)
  have hMp_dvd_two_H : M / p ∣ 2 ^ H - 1 := hMp_dvd_Q'.trans hQ'_dvd_two_H
  have hLp_dvd_two_H : L / p ∣ 2 ^ H - 1 := hLp_dvd_Q'.trans hQ'_dvd_two_H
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
    have hcop : Nat.Coprime 2 Q' := Nat.coprime_two_left.mpr hQ'_odd
    exact ((ZMod.isUnit_iff_coprime 2 Q').mpr hcop).isOfFinOrder.orderOf_pos
  have hM_ndvd_two_H : ¬M ∣ 2 ^ H - 1 := by
    intro hdvd
    have hord_dvd : orderOf (2 : ZMod M) ∣ H :=
      (orderOf_dvd_iff_pow_eq_one).mpr
        ((zmod_two_pow_eq_one_iff_dvd M H).mpr hdvd)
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
        ((zmod_two_pow_eq_one_iff_dvd L H).mpr hdvd)
    have hv_le : padicValNat p (orderOf (2 : ZMod L)) ≤ padicValNat p H :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hH_pos.ne').mp
        (pow_padicValNat_dvd.trans hord_dvd)
    have hloL' : j - wieferichDepth p ≤ padicValNat p (orderOf (2 : ZMod L)) := by
      dsimp [j]
      rw [hjℓ]
      exact hlo_L (by rw [← hjℓ]; change 0 < j; omega)
    omega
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
  have hord_inv (z : K) : orderOf z⁻¹ = orderOf z := by
    apply Nat.dvd_antisymm
    · rw [orderOf_dvd_iff_pow_eq_one, inv_pow, pow_orderOf_eq_one, inv_one]
    · have h : (z⁻¹) ^ orderOf z⁻¹ = 1 := pow_orderOf_eq_one z⁻¹
      rw [inv_pow, inv_eq_one] at h
      exact (orderOf_dvd_iff_pow_eq_one).mpr h
  simp only [Finset.sum_add_distrib] at hsum_all
  rw [sum_frobenius_step_eq_zero_general hp_dvd_Mp hMp_mul
        hMp_dvd_two_H hM_ndvd_two_H hζ,
    sum_frobenius_step_eq_zero_general hp_dvd_Mp hMp_mul
        hMp_dvd_two_H hM_ndvd_two_H ((hord_inv ζ).trans hζ),
    sum_frobenius_step_eq_zero_general hp_dvd_Lp hLp_mul
        hLp_dvd_two_H hL_ndvd_two_H hη,
    sum_frobenius_step_eq_zero_general hp_dvd_Lp hLp_mul
        hLp_dvd_two_H hL_ndvd_two_H ((hord_inv η).trans hη)] at hsum_all
  simp only [add_zero, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
    mul_one] at hsum_all
  obtain ⟨m, rfl⟩ := hp_odd
  have hp_one : ((2 * m + 1 : ℕ) : K) = 1 := by
    push_cast
    simp [CharTwo.two_eq_zero]
  exact one_ne_zero (hp_one ▸ hsum_all)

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
  have hNFlat_odd : Odd (sTruncation S N) := sTruncation_odd hS_odd N
  have hN_not_even : ¬Even N := Nat.not_even_iff_odd.mpr hN_odd
  rcases (eval₂_fib_eq_zero_iff N a).mp ha1 with ⟨_, hev⟩ |
      ⟨ζ, hζ1, hζpow, haζ⟩
  · exact False.elim (hN_not_even hev)
  rcases (eval₂_fib_eq_zero_iff N (a + 1)).mp ha2 with ⟨_, hev⟩ |
      ⟨η, hη1, hηpow, haη⟩
  · exact False.elim (hN_not_even hev)
  let M := orderOf ζ
  let L := orderOf η
  have hM_dvd_N : M ∣ N := (orderOf_dvd_iff_pow_eq_one).mpr hζpow
  have hL_dvd_N : L ∣ N := (orderOf_dvd_iff_pow_eq_one).mpr hηpow
  have hM_pos : 0 < M := Nat.pos_of_dvd_of_pos hM_dvd_N hsupp.1
  have hL_pos : 0 < L := Nat.pos_of_dvd_of_pos hL_dvd_N hsupp.1
  have hM_gt : 1 < M := by
    by_contra hle
    have hM1 : M = 1 := by omega
    exact hζ1 (orderOf_eq_one_iff.mp hM1)
  have hL_gt : 1 < L := by
    by_contra hle
    have hL1 : L = 1 := by omega
    exact hη1 (orderOf_eq_one_iff.mp hL1)
  have hM_odd : Odd M := Odd.of_dvd_nat hN_odd hM_dvd_N
  have hL_odd : Odd L := Odd.of_dvd_nat hN_odd hL_dvd_N
  have hM_supp : IsSupportedOn S M :=
    isSupportedOn_of_dvd hM_pos hM_dvd_N hsupp
  have hL_supp : IsSupportedOn S L :=
    isSupportedOn_of_dvd hL_pos hL_dvd_N hsupp
  have hdegζ := finrank_adjoin_add_inv_eq_signedOrder hM_gt hM_odd
    (rfl : orderOf ζ = M)
  have hdegη := finrank_adjoin_add_inv_eq_signedOrder hL_gt hL_odd
    (rfl : orderOf η = L)
  have hadj :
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
      have ha_eq : (a + 1) + 1 = a := by
        calc
          (a + 1) + 1 = a + (1 + 1) := by ring
          _ = a := by rw [CharTwo.add_self_eq_zero, add_zero]
      have hmem : (a + 1) + 1 ∈
          IntermediateField.adjoin (ZMod 2) ({a + 1} : Set K) :=
        add_mem (IntermediateField.mem_adjoin_simple_self (ZMod 2) (a + 1))
          (one_mem _)
      rwa [ha_eq] at hmem
  rw [← haζ] at hdegζ
  rw [← haη, hadj] at hdegη
  have hρ_eq :
      signedOrder 2 M (Nat.coprime_two_left.mpr hM_odd) =
        signedOrder 2 L (Nat.coprime_two_left.mpr hL_odd) :=
    hdegζ.symm.trans hdegη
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
      · have hM0 : 0 < padicValNat p M := by omega
        have hloM' := hlo_M hM0
        have hL0 : 0 < padicValNat p L := by omega
        have hloL' := hlo_L hL0
        omega
      · have hL0 : 0 < padicValNat p L := by omega
        have hloL' := hlo_L hL0
        have hM0 : 0 < padicValNat p M := by omega
        have hloM' := hlo_M hM0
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
    have : Fact p.Prime := ⟨hp_prime⟩
    have hle_N : padicValNat p M ≤ padicValNat p N :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hsupp.1.ne').mp
        (pow_padicValNat_dvd.trans hM_dvd_N)
    have hle_C : padicValNat p M ≤ supportThreshold S p :=
      (hbound_all p hp).1
    exact pow_dvd_pow p (le_min hle_N hle_C)
  have hL_dvd_NFlat : L ∣ sTruncation S N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hL_supp]
    unfold sTruncation
    apply Finset.prod_dvd_prod_of_dvd
    intro p hp
    have hp_prime : p.Prime := hS_prime p hp
    have : Fact p.Prime := ⟨hp_prime⟩
    have hle_N : padicValNat p L ≤ padicValNat p N :=
      (padicValNat_dvd_iff_le_of_ne_one hp_prime.ne_one hsupp.1.ne').mp
        (pow_padicValNat_dvd.trans hL_dvd_N)
    have hle_C : padicValNat p L ≤ supportThreshold S p :=
      (hbound_all p hp).2
    exact pow_dvd_pow p (le_min hle_N hle_C)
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
  let NFlat := sTruncation S N
  have hN_pos : 0 < N := hsupp.1
  have hNFlat_pos : 0 < NFlat := sTruncation_pos hS_prime N
  have hN_succ : N - 1 + 1 = N := Nat.sub_add_cancel hN_pos
  have hNFlat_succ : NFlat - 1 + 1 = NFlat := Nat.sub_add_cancel hNFlat_pos
  have hle : gcdDegree (NFlat - 1) (NFlat - 1) ≤ gcdDegree (N - 1) (N - 1) := by
    apply gcdDegree_mono_of_dvd <;>
      rw [hNFlat_succ, hN_succ] <;>
      exact sTruncation_dvd hS_prime hsupp
  apply le_antisymm _ hle
  have hN_odd : Odd N := by
    rw [← prod_pow_padicValNat_eq_self hS_prime hsupp]
    exact prod_odd _ (fun p hp => Odd.pow (hS_odd p hp))
  have hNFlat_odd : Odd NFlat := sTruncation_odd hS_odd N
  obtain ⟨rN, hrN⟩ := hN_odd
  obtain ⟨rF, hrF⟩ := hNFlat_odd
  let RN := fib (rN + 1) + fib rN
  let RF := fib (rF + 1) + fib rF
  let GN := gcd RN (RN.comp (X + 1))
  let GF := gcd RF (RF.comp (X + 1))
  have hfib_N : fib N = RN ^ 2 := by
    rw [hrN]
    exact fib_odd_square rN
  have hfib_F : fib NFlat = RF ^ 2 := by
    rw [hrF]
    exact fib_odd_square rF
  have hgcd_N : gcd (fib N) ((fib N).comp (X + 1)) = GN ^ 2 := by
    rw [hfib_N, pow_comp, OreGCD.gcd_sq_f2_polynomial]
  have hgcd_F : gcd (fib NFlat) ((fib NFlat).comp (X + 1)) = GF ^ 2 := by
    rw [hfib_F, pow_comp, OreGCD.gcd_sq_f2_polynomial]
  have hGN_sq : Squarefree GN :=
    Squarefree.gcd_left _ (fib_odd_square_root_squarefree rN)
  have hGF0 : GF ^ 2 ≠ 0 := by
    rw [← hgcd_F]
    intro hg
    have h0 := ((gcd_eq_zero_iff _ _).mp hg).1
    rw [← hNFlat_succ] at h0
    exact fib_succ_ne_zero (NFlat - 1) h0
  have hdvd : GN ∣ GF := by
    apply dvd_of_squarefree_of_root_imp hGN_sq
    intro a ha
    let f : ZMod 2 →+* AlgebraicClosure (ZMod 2) :=
      ZMod.castHom (dvd_refl 2) (AlgebraicClosure (ZMod 2))
    have ha_sq : eval₂ f a (GN ^ 2) = 0 := by
      rw [pow_two, eval₂_mul, ha, zero_mul]
    have ha_fib_N : eval₂ f a (fib N) = 0 := by
      have hd : GN ^ 2 ∣ fib N :=
        hgcd_N ▸ gcd_dvd_left (fib N) ((fib N).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      rw [hq, eval₂_mul, ha_sq, zero_mul]
    have ha_shift_N : eval₂ f (a + 1) (fib N) = 0 := by
      have hd : GN ^ 2 ∣ (fib N).comp (X + 1) :=
        hgcd_N ▸ gcd_dvd_right (fib N) ((fib N).comp (X + 1))
      obtain ⟨q, hq⟩ := hd
      have hcomp : eval₂ f a ((fib N).comp (X + 1)) = 0 := by
        rw [hq, eval₂_mul, ha_sq, zero_mul]
      simpa [eval₂_comp] using hcomp
    obtain ⟨ha_fib_F, ha_shift_F⟩ :=
      common_root_fib_imp_sTruncation hS_prime hS_odd hsupp a
        ha_fib_N ha_shift_N
    have hshift_eval_F : eval₂ f a ((fib NFlat).comp (X + 1)) = 0 := by
      simpa [eval₂_comp] using ha_shift_F
    have ha_GF_sq : eval₂ f a (GF ^ 2) = 0 := by
      rw [← hgcd_F]
      exact eval₂_gcd_eq_zero f a ha_fib_F hshift_eval_F
    rw [pow_two, eval₂_mul] at ha_GF_sq
    exact (mul_eq_zero.mp ha_GF_sq).elim id id
  unfold gcdDegree
  rw [hN_succ, hNFlat_succ, hgcd_N, hgcd_F]
  exact Polynomial.natDegree_le_of_dvd (pow_dvd_pow_of_dvd hdvd 2) hGF0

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
