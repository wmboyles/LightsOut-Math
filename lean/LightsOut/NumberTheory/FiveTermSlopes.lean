import LightsOut.NumberTheory.PrimePowerStabilization
import LightsOut.Nullity.Values

/-! Arithmetic restrictions on a five-term relation with coordinates
`(u, u^s)`, where `u` has exact order `N`. -/

namespace LightsOutNumberTheory

open Polynomial GridFibonacci GridNullityValues

/-- Membership in the subgroup of signed powers of two modulo `N`. -/
def IsSignedPowerOfTwo {N : ℕ} (x : ZMod N) : Prop :=
  ∃ r : ℕ, (2 : ZMod N) ^ r = x ∨ (2 : ZMod N) ^ r = -x

/-- Every representation of `s` by a fraction `±a/b` modulo `N` has
height at least `ρ`. -/
def SlopeHeightBound (N s ρ : ℕ) : Prop :=
  ∀ a b : ℕ, b.Coprime N →
    ((a : ZMod N) = b * (s : ZMod N) ∨ (a : ZMod N) = -(b * (s : ZMod N))) →
    ρ ≤ max a b

/-- A square root of `-1` cannot be a short fraction: `p^j ∣ a² + b²`,
whereas two entries below `ρ₂(p) ≤ (p-1)/2` would have sum of squares
strictly below `p²`. -/
theorem slopeHeightBound_of_sq_eq_neg_one {p j s : ℕ} (hp : p.Prime) (ho : Odd p)
    (hj : 2 ≤ j) (hs : (s : ZMod (p ^ j)) ^ 2 = -1) :
    SlopeHeightBound (p ^ j) s (signedOrder 2 p (Nat.coprime_two_left.mpr ho)) := by
  intro a b hb hab
  have : NeZero p := ⟨hp.ne_zero⟩
  have hcard := Finset.card_le_univ (signedPowerResidues p (Nat.coprime_two_left.mpr ho))
  rw [card_signedPowerResidues hp.one_lt ho, ZMod.card_units_eq_totient, Nat.totient_prime hp]
    at hcard
  have hdiv : p ^ j ∣ a ^ 2 + b ^ 2 := by
    rw [← ZMod.natCast_eq_zero_iff]
    push_cast
    rcases hab with h | h <;> rw [h] <;> simp [mul_pow, hs]
  have hb0 : b ≠ 0 := by
    intro he
    rw [he, Nat.coprime_zero_left] at hb
    exact (Nat.one_lt_pow (by omega : j ≠ 0) hp.one_lt).ne' hb
  have hle := (Nat.pow_le_pow_right hp.pos hj).trans (Nat.le_of_dvd (by positivity) hdiv)
  by_contra! hlt
  have ha : 2 * a < p := by omega
  have hb' : 2 * b < p := by omega
  nlinarith

/-- The fraction `s/1` recovers the lower bound on the normalized slope. -/
theorem SlopeHeightBound.signedOrder_le {p N s : ℕ} (hp3 : 3 < p) (ho : Odd p)
    (h : SlopeHeightBound N s (signedOrder 2 p (Nat.coprime_two_left.mpr ho))) :
    signedOrder 2 p (Nat.coprime_two_left.mpr ho) ≤ s := by
  have hs := h s 1 (Nat.coprime_one_left _) (Or.inl (by simp))
  obtain ⟨hpos, hord⟩ := signedOrder_spec 2 p (Nat.coprime_two_left.mpr ho)
  by_contra! hlt
  rw [show signedOrder 2 p (Nat.coprime_two_left.mpr ho) = 1 by omega] at hord
  simp only [Nat.cast_ofNat, zmod_two_pow_eq_one_iff, zmod_two_pow_eq_neg_one_iff] at hord
  rcases hord with h1 | h1
  · exact Nat.not_dvd_of_pos_of_lt (by decide : 0 < (2 : ℕ) ^ 1 - 1) (by omega) h1
  · exact Nat.not_dvd_of_pos_of_lt (by decide : 0 < (2 : ℕ) ^ 1 + 1) (by omega) h1

section Slopes

variable {K : Type*} [Field K] {N : ℕ} {u : K}

private theorem reciprocalSum_pow_eq_iff (hN : 0 < N) (hu : orderOf u = N) (a b : ℕ) :
    reciprocalSum (u ^ a) = reciprocalSum (u ^ b) ↔
      (a : ZMod N) = b ∨ (a : ZMod N) = -↑b := by
  have hu0 := (IsPrimitiveRoot.iff_orderOf.mpr hu).ne_zero hN.ne'
  let z := Units.mk0 u hu0
  have hz : orderOf z = N := by rw [← orderOf_units]; exact hu
  have he : u ^ a = u ^ b ↔ (a : ZMod N) = b := by
    change (z : K) ^ a = (z : K) ^ b ↔ _
    rw [← Units.val_pow_eq_pow_val, ← Units.val_pow_eq_pow_val, Units.val_inj,
      pow_eq_pow_iff_modEq, hz, ZMod.natCast_eq_natCast_iff, Nat.ModEq.comm]
  rw [reciprocalSum, reciprocalSum,
    add_inv_eq_add_inv_iff _ _ (pow_ne_zero _ hu0) (pow_ne_zero _ hu0), he,
    ← mul_eq_one_iff_eq_inv₀ (pow_ne_zero _ hu0), ← pow_add, ← orderOf_dvd_iff_pow_eq_one,
    hu, ← ZMod.natCast_eq_zero_iff, Nat.cast_add, eq_neg_iff_add_eq_zero]

private theorem exists_primitive_power_preimage (hN : 1 < N) (hu : orderOf u = N)
    {b : ℕ} (hb : b.Coprime N) : ∃ w : K, orderOf w = N ∧ w ^ b = u := by
  have : NeZero N := ⟨by omega⟩
  let t : ZMod N := ↑((ZMod.unitOfCoprime b hb)⁻¹)
  have ht : t * (b : ZMod N) = 1 := by
    simpa only [t, Units.val_mul, Units.val_one, ZMod.coe_unitOfCoprime] using
      congrArg Units.val (inv_mul_cancel (ZMod.unitOfCoprime b hb))
  have hpow : (u ^ t.val) ^ b = u := by
    have hd : t.val * b ≡ 1 [MOD N] := (ZMod.natCast_eq_natCast_iff _ _ _).mp
      (by rw [Nat.cast_mul, ZMod.natCast_zmod_val, Nat.cast_one, ht])
    rw [← pow_mul, ← pow_mod_orderOf, hu,
      show t.val * b % N = 1 from Eq.trans hd (Nat.mod_eq_of_lt hN), pow_one]
  refine ⟨u ^ t.val, Nat.dvd_antisymm ((orderOf_pow_dvd _).trans hu.dvd) ?_, hpow⟩
  have hdiv := orderOf_pow_dvd (x := u ^ t.val) b
  rwa [hpow, hu] at hdiv

variable [CharP K 2]

/-- No fraction `±a/b` of height less than `ρ₂(N)` can represent the slope.
Only the denominator needs to be a unit, so this also tests mixed orders. -/
theorem signedOrder_le_max_of_five_term_slope (hN : 1 < N) (ho : Odd N)
    (hu : orderOf u = N) {s : ℕ} (h : reciprocalSum u + 1 = reciprocalSum (u ^ s)) :
    SlopeHeightBound N s (signedOrder 2 N (Nat.coprime_two_left.mpr ho)) := by
  intro a b hb hab
  obtain ⟨w, hw, hwu⟩ := exists_primitive_power_preimage hN hu hb
  have he : reciprocalSum (w ^ a) = reciprocalSum (u ^ s) := by
    rw [← hwu, ← pow_mul, reciprocalSum_pow_eq_iff (by omega) hw, Nat.cast_mul]
    exact hab
  rw [max_comm]
  apply signedOrder_le_max_of_five_term_powers hN ho hw
  rwa [hwu, he]

private theorem frobenius_trace_iff (hN : 0 < N) (hu : orderOf u = N) (r s : ℕ) :
    reciprocalSum u ^ (2 ^ r) = reciprocalSum (u ^ s) ↔
      (2 : ZMod N) ^ r = s ∨ (2 : ZMod N) ^ r = -↑s := by
  rw [← reciprocalSum_frobenius, reciprocalSum_pow_eq_iff hN hu, Nat.cast_pow, Nat.cast_ofNat]

/-- A signed Frobenius slope swaps the two distinct traces, so its square
acts by inversion. -/
theorem sq_eq_neg_one_of_five_term_signed_slope {p j s : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hj : 0 < j)
    (hu : orderOf u = p ^ j) (h : reciprocalSum u + 1 = reciprocalSum (u ^ s))
    (hs : IsSignedPowerOfTwo (s : ZMod (p ^ j))) :
    (s : ZMod (p ^ j)) ^ 2 = -1 := by
  obtain ⟨r, hr⟩ := hs
  have ht := frobenius_trace_iff (pow_pos hp.pos j) hu
  have hswap := ((ht r s).mpr hr).trans h.symm
  have hfix : reciprocalSum u ^ (2 ^ (r + r)) = reciprocalSum (u ^ 1) := by
    rw [pow_one, pow_add, pow_mul, hswap, add_pow_char_pow, one_pow, hswap, add_assoc,
      CharTwo.add_self_eq_zero, add_zero]
  have hsquare := (ht (r + r) 1).mp hfix
  rw [pow_add, ← pow_two, Nat.cast_one] at hsquare
  have hne : ((2 : ZMod (p ^ j)) ^ r) ^ 2 ≠ 1 := by
    intro he
    have hp2 : p ≠ 2 := fun h2 => Nat.not_even_iff_odd.mpr hodd (h2 ▸ even_two)
    have hsgn := sq_eq_one_mod_odd_prime_pow hp hp2 hj _ he
    have hfix' := (ht r 1).mpr (by simpa using hsgn)
    rw [pow_one, hswap] at hfix'
    exact one_ne_zero (add_left_cancel (hfix'.trans (add_zero _).symm))
  have hsq := hsquare.resolve_left hne
  rcases hr with he | he
  · rwa [he] at hsq
  · rwa [he, neg_sq] at hsq

/-- The divisibility by eight needs no field witness: a signed square root
of `-1` has order four, and the two-adic restriction rules out exactly two
factors of two in the order of `2`. -/
theorem eight_dvd_orderOf_of_signed_sq_eq_neg_one {p j s : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hj : 0 < j)
    (hc : j ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (htwo : padicValNat 2 (orderOf (2 : ZMod p)) ≠ 2)
    (hs : IsSignedPowerOfTwo (s : ZMod (p ^ j))) (hneg : (s : ZMod (p ^ j)) ^ 2 = -1) :
    8 ∣ orderOf (2 : ZMod p) := by
  obtain ⟨r, hr⟩ := hs
  have hsq : ((2 : ZMod (p ^ j)) ^ r) ^ 2 = -1 := by
    rcases hr with he | he <;> simp [he, hneg]
  have hm : 2 < p ^ j := by
    have := hp.two_le
    have := Nat.le_self_pow hj.ne' p
    obtain ⟨t, ht⟩ := hodd
    omega
  have hord : orderOf ((2 : ZMod (p ^ j)) ^ r) = 2 ^ (1 + 1) := by
    apply orderOf_eq_prime_pow
    · rw [pow_one, hsq, ZMod.neg_one_eq_one_iff]; omega
    · rw [pow_succ (2 : ℕ), pow_one, pow_mul, hsq, neg_one_sq]
  have h4 := orderOf_pow_dvd (x := (2 : ZMod (p ^ j))) r
  rw [hord, orderOf_two_mod_prime_pow hp hodd hj, Nat.sub_eq_zero_of_le hc,
    pow_zero, mul_one] at h4
  have hpos := (two_order_pos hp hodd).ne'
  have hle := (padicValNat_dvd_iff_le hpos).mp h4
  exact (padicValNat_dvd_iff_le hpos).mpr
    (show 3 ≤ padicValNat 2 (orderOf (2 : ZMod p)) by omega)

theorem five_term_signed_slope {p j s : ℕ} (hp : p.Prime) (hodd : Odd p) (hj : 0 < j)
    (hc : j ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    (htwo : padicValNat 2 (orderOf (2 : ZMod p)) ≠ 2)
    (hu : orderOf u = p ^ j) (h : reciprocalSum u + 1 = reciprocalSum (u ^ s))
    (hs : IsSignedPowerOfTwo (s : ZMod (p ^ j))) :
    (s : ZMod (p ^ j)) ^ 2 = -1 ∧ 8 ∣ orderOf (2 : ZMod p) := by
  have hsq := sq_eq_neg_one_of_five_term_signed_slope hp hodd hj hu h hs
  exact ⟨hsq, eight_dvd_orderOf_of_signed_sq_eq_neg_one hp hodd hj hc htwo hs hsq⟩

end Slopes

section Multipliers

/-- For odd `m > 1`, `Q = D_m + X` has odd degree, so it is not invariant
under translation by one. Its sum with its translate is invariant. -/
private theorem multiplier_polynomial {m : ℕ} (hm : 1 < m) (ho : Odd m) :
    let Q := X * fib m + X
    ∃ H : (ZMod 2)[X], H ≠ 0 ∧ 2 * H.natDegree < m ∧
      Q + Q.comp (X + 1) = H.comp (X ^ 2 + X) := by
  intro Q
  let P := Q + Q.comp (X + 1)
  have hQ : Q.natDegree = m := by
    obtain ⟨t, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
    have h : (X * fib (t + 1)).natDegree = t + 1 := by
      rw [natDegree_X_mul (fib_succ_ne_zero t), (fib_succ_isMonicOfDegree t).natDegree_eq]
    exact (natDegree_add_eq_left_of_natDegree_lt (by rw [natDegree_X, h]; exact hm)).trans h
  have hP : P.comp (X + 1) = P := by
    dsimp only [P]
    rw [add_comp, shift_twice, add_comm]
  have hne : P ≠ 0 := by
    intro he
    have hE := even_natDegree_of_shift_invariant Q (CharTwo.add_eq_zero.mp he).symm
    exact Nat.not_even_iff_odd.mpr ho (hQ ▸ hE)
  have hle : P.natDegree ≤ m := by
    apply natDegree_add_le_of_degree_le hQ.le
    simp [natDegree_comp, hQ]
  have hlt : P.natDegree < m := lt_of_le_of_ne hle fun he =>
    Nat.not_even_iff_odd.mpr ho (he ▸ even_natDegree_of_shift_invariant P hP)
  obtain ⟨H, hH⟩ := exists_comp_quadratic_of_shift_invariant P hP
  refine ⟨H, ?_, ?_, hH⟩
  · intro h0
    exact hne (by rw [hH, h0, zero_comp])
  · have h2 : (X ^ 2 + X : (ZMod 2)[X]).natDegree = 2 := by compute_degree; decide
    rwa [hH, natDegree_comp, h2, mul_comm] at hlt

open IntermediateField in
private theorem exists_frobenius_period_le {K : Type*} [Field K] [Algebra (ZMod 2) K]
    {z : K} (hz : IsIntegral (ZMod 2) z) {P : (ZMod 2)[X]} (hp : P ≠ 0) (he : aeval z P = 0) :
    ∃ d : ℕ, 0 < d ∧ d ≤ P.natDegree ∧ z ^ (2 ^ d) = z := by
  let F := (ZMod 2)⟮z⟯
  let a : F := ⟨z, mem_adjoin_simple_self _ _⟩
  have : FiniteDimensional (ZMod 2) F := finiteDimensional_adjoin (S := {z}) (by simpa using hz)
  have : Finite F := Module.finite_of_finite (ZMod 2)
  let : Fintype F := Fintype.ofFinite F
  refine ⟨Module.finrank (ZMod 2) F, Module.finrank_pos, ?_, ?_⟩
  · dsimp only [F]
    rw [IntermediateField.adjoin.finrank hz]
    exact natDegree_le_of_dvd (minpoly.dvd _ _ he) hp
  · have h := FiniteField.pow_card a
    rw [@Module.card_eq_pow_finrank (K := ZMod 2), ZMod.card] at h
    exact congrArg (fun t : F => (t : K)) h

/-- A nontrivial odd signed power `m` must exceed the signed order. Unless
the slope is also a signed power, it must exceed twice the signed order:
the two translated traces then belong to distinct Frobenius orbits. -/
theorem signedOrder_lt_odd_multiplier_of_five_term {K : Type*} [Field K] [CharP K 2]
    {N s : ℕ} (ho : Odd N) {u : K} (hu : orderOf u = N)
    (hrel : reciprocalSum u + 1 = reciprocalSum (u ^ s))
    (m : ℕ) (hm : 1 < m) (hmo : Odd m) (hmul : IsSignedPowerOfTwo (m : ZMod N)) :
    let ρ := signedOrder 2 N (Nat.coprime_two_left.mpr ho)
    ρ < m ∧ (¬IsSignedPowerOfTwo (s : ZMod N) → 2 * ρ < m) := by
  intro ρ
  let := ZMod.algebra K 2
  let Q := X * fib m + X
  let a := reciprocalSum u
  obtain ⟨r, hr⟩ := hmul
  obtain ⟨H, hH0, hdeg, hH⟩ := multiplier_polynomial hm hmo
  have hu0 := (IsPrimitiveRoot.iff_orderOf.mpr hu).ne_zero ho.pos.ne'
  have hQ (n : ℕ) : aeval (reciprocalSum (u ^ n)) Q =
      reciprocalSum (u ^ n) ^ (2 ^ r) + reciprocalSum (u ^ n) := by
    have he : reciprocalSum (u ^ n) ^ (2 ^ r) = reciprocalSum ((u ^ n) ^ m) := by
      rw [← reciprocalSum_frobenius, ← pow_mul, ← pow_mul, reciprocalSum_pow_eq_iff ho.pos hu]
      push_cast
      rcases hr with he | he <;> simp [he]
    rw [he]
    change eval₂ (ZMod.castHom (dvd_refl 2) K) (u ^ n + (u ^ n)⁻¹) (X * fib m + X) = _
    rw [eval₂_add, eval₂_mul, eval₂_X, mul_eval₂_fib_eq_pow_add_inv_pow _ (pow_ne_zero n hu0),
      inv_pow]
    rfl
  have hroot : aeval (a ^ 2 + a) H = 0 := by
    have h1 : aeval a Q = a ^ (2 ^ r) + a := by simpa only [pow_one] using hQ 1
    have hsum : aeval a (Q + Q.comp (X + 1)) = 0 := by
      rw [map_add, h1, aeval_comp, show aeval a (X + 1 : (ZMod 2)[X]) = a + 1 by simp,
        show a + 1 = _ from hrel, hQ s, ← hrel, add_pow_char_pow, one_pow]
      dsimp only [a]
      grind
    rw [hH, aeval_comp] at hsum
    simpa only [map_add, map_pow, aeval_X] using hsum
  have hi : IsIntegral (ZMod 2) a := isIntegral_add_inv_of_orderOf u ho.pos hu
  obtain ⟨d, hd, hle, hfix⟩ := exists_frobenius_period_le ((hi.pow 2).add hi) hH0 hroot
  have hperiod (i : ℕ) (hi : 0 < i) (he : a ^ (2 ^ i) = a) : ρ ≤ i := by
    apply signedOrder_le_of_pow_eq_one_or_neg_one _ _ _ _ hi
    simpa only [Nat.cast_one, Nat.cast_ofNat] using
      (frobenius_trace_iff ho.pos hu i 1).mp (by rw [pow_one]; exact he)
  -- Fixing a² + a either fixes a or interchanges a and a + 1.
  rw [add_pow_char_pow, pow_right_comm] at hfix
  have hmul : (a ^ (2 ^ d) + a) * (a ^ (2 ^ d) + (a + 1)) = 0 := by grind
  rw [mul_eq_zero, CharTwo.add_eq_zero, CharTwo.add_eq_zero] at hmul
  rcases hmul with he | he
  · have := hperiod d hd he
    omega
  · have hs : IsSignedPowerOfTwo (s : ZMod N) :=
      ⟨d, (frobenius_trace_iff ho.pos hu d s).mp (he.trans hrel)⟩
    have : ρ ≤ d + d := hperiod _ (by omega) (by
      rw [pow_add, pow_mul, he, add_pow_char_pow, one_pow, he, add_assoc,
        CharTwo.add_self_eq_zero, add_zero])
    exact ⟨by omega, fun hn => (hn hs).elim⟩

end Multipliers

end LightsOutNumberTheory
