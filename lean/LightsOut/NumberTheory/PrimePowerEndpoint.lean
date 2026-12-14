import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure
import Mathlib.Tactic.NormNum.Prime
import LightsOut.ExternalResults.Sutner
import LightsOut.Fibonacci.Roots
import LightsOut.NumberTheory.PrimePowerOrder
import LightsOut.NumberTheory.SignedOrderPrimePower

/-! The cubic and two-factor trace–norm exclusions from
`tex/ai_gen/prime_power_endpoint/prime_power_endpoint.tex`, Section 2.
We express the traces and norms as sums and products of Frobenius powers,
so the identities work in any ambient field of characteristic two. -/

namespace LightsOutNumberTheory

theorem two_factor_shift_le (t : ℕ) :
    (2 : ℕ) ^ (t + 1) ≤ 2 ^ (2 * t + 1) + 1 :=
  (Nat.pow_le_pow_right (by decide) (by omega : t + 1 ≤ 2 * t + 1)).trans (Nat.le_succ _)

private theorem two_factor_mul (t : ℕ) :
    let q := 2 ^ (2 * t + 1)
    let s := 2 ^ (t + 1)
    (q + 1 - s) * (q + 1 + s) = q ^ 2 + 1 := by
  intro q s
  have hs : s ^ 2 = 2 * q := by
    change (2 ^ (t + 1)) ^ 2 = 2 * 2 ^ (2 * t + 1)
    rw [← pow_mul, ← pow_succ']
    congr 1
    omega
  rw [Nat.sub_mul]
  have he : (q + 1) * (q + 1 + s) = s * (q + 1 + s) + (q ^ 2 + 1) := by
    nlinarith only [hs]
  rw [he, Nat.add_sub_cancel_left]

section CharTwo

variable {K : Type*} [Field K] [CharP K 2]

/-- The trace coordinate on the five-term curve. -/
def reciprocalSum (u : K) : K := u + u⁻¹

theorem reciprocalSum_frobenius (u : K) (r : ℕ) :
    reciprocalSum (u ^ (2 ^ r)) = (reciprocalSum u) ^ (2 ^ r) := by
  simp only [reciprocalSum, add_pow_char_pow, inv_pow]

private theorem reciprocalSum_eq_zero_iff {u : K} (hu : u ≠ 0) :
    reciprocalSum u = 0 ↔ u = 1 := by
  constructor
  · intro h
    have he : u = u⁻¹ := CharTwo.add_eq_zero.mp h
    apply CharTwo.sq_injective
    calc
      u ^ 2 = u * u := pow_two u
      _ = u * u⁻¹ := congrArg (u * ·) he
      _ = 1 ^ 2 := by rw [mul_inv_cancel₀ hu, one_pow]
  · rintro rfl
    simp [reciprocalSum, CharTwo.add_self_eq_zero]

theorem orderOf_eq_three_of_reciprocalSum_eq_one {u : K}
    (h : reciprocalSum u = 1) : orderOf u = 3 := by
  have hu : u ≠ 0 := by rintro rfl; simp [reciprocalSum] at h
  have hs : u ^ 2 + 1 = u := by
    calc
      u ^ 2 + 1 = u * reciprocalSum u := by
        rw [reciprocalSum, mul_add, mul_inv_cancel₀ hu, pow_two]
      _ = u := by rw [h, mul_one]
  have hsq : u ^ 2 = u + 1 := CharTwo.add_eq_iff_eq_add.mp hs
  apply orderOf_eq_prime (p := 3)
  · calc
      u ^ 3 = u ^ 2 * u := pow_succ u 2
      _ = (u + 1) * u := by rw [hsq]
      _ = u ^ 2 + u := by ring
      _ = 1 := by rw [hsq, add_right_comm, CharTwo.add_self_eq_zero, zero_add]
  · intro he
    simp [he, reciprocalSum, CharTwo.add_self_eq_zero] at h

private theorem reciprocalSum_eq_sq_mul_inv {u : K} (hu : u ≠ 0) :
    reciprocalSum u = (u + 1) ^ 2 * u⁻¹ := by
  rw [CharTwo.add_sq, one_pow, add_mul, pow_two, mul_assoc, mul_inv_cancel₀ hu,
    mul_one, one_mul, reciprocalSum]

private theorem cubic_norm_law {x y z : K} (h : x * y * z = 1) :
    reciprocalSum x * reciprocalSum y * reciprocalSum z =
      (reciprocalSum x + reciprocalSum y + reciprocalSum z) ^ 2 := by
  have hx : x ≠ 0 := by rintro rfl; simp at h
  have hy : y ≠ 0 := by rintro rfl; simp at h
  have hz : z ≠ 0 := by rintro rfl; simp at h
  have hxy : x * y = z⁻¹ := eq_inv_of_mul_eq_one_left h
  have hxz : x * z = y⁻¹ := eq_inv_of_mul_eq_one_left (by rwa [mul_right_comm])
  have hyz : y * z = x⁻¹ := eq_inv_of_mul_eq_one_left (by rwa [mul_comm, ← mul_assoc])
  have hprod : (x + 1) * (y + 1) * (z + 1) =
      reciprocalSum x + reciprocalSum y + reciprocalSum z := by
    calc
      _ = (x * y * z + 1) + (x + y + z) + (x * y + x * z + y * z) := by ring
      _ = _ := by
        rw [h, CharTwo.add_self_eq_zero, zero_add, hxy, hxz, hyz]
        unfold reciprocalSum
        ring
  have hinv : x⁻¹ * y⁻¹ * z⁻¹ = 1 := by rw [← mul_inv, ← mul_inv, h, inv_one]
  calc
    _ = ((x + 1) * (y + 1) * (z + 1)) ^ 2 * (x⁻¹ * y⁻¹ * z⁻¹) := by
      rw [reciprocalSum_eq_sq_mul_inv hx, reciprocalSum_eq_sq_mul_inv hy,
        reciprocalSum_eq_sq_mul_inv hz]
      ring
    _ = _ := by rw [hinv, mul_one, hprod]

private theorem cubic_norm_data (r : ℕ) {u : K}
    (hu : u ^ ((2 ^ r) ^ 2 + 2 ^ r + 1) = 1) :
    let q := 2 ^ r
    let a := reciprocalSum u
    a * a ^ q * (a ^ q) ^ q = (a + a ^ q + (a ^ q) ^ q) ^ 2 ∧
      ((a ^ q) ^ q) ^ q = a := by
  intro q a
  change u ^ (q ^ 2 + q + 1) = 1 at hu
  have hprod : u * u ^ q * (u ^ q) ^ q = 1 := by
    rw [← pow_mul, ← pow_succ', ← pow_add, show q + 1 + q * q = q ^ 2 + q + 1 by ring]
    exact hu
  have hcycle : ((u ^ q) ^ q) ^ q = u := by
    have h : (u ^ q * (u ^ q) ^ q) * ((u ^ q) ^ q) ^ q = 1 := by
      simpa only [mul_pow, one_pow] using congrArg (fun x : K => x ^ q) hprod
    have h' : (u ^ q * (u ^ q) ^ q) * u = 1 := by rw [mul_comm _ u, ← mul_assoc, hprod]
    have hne : u ^ q * (u ^ q) ^ q ≠ 0 := by
      intro he
      rw [he, zero_mul] at h
      exact zero_ne_one h
    exact mul_left_cancel₀ hne (h.trans h'.symm)
  constructor
  · simpa only [q, a, reciprocalSum_frobenius] using cubic_norm_law hprod
  · have h := congrArg reciprocalSum hcycle
    simpa only [q, a, reciprocalSum_frobenius] using h

/-- In the cubic norm-one group, two reciprocal sums can differ by one
only when one coordinate is the identity and the other has order three. -/
theorem cubic_exclusion (r : ℕ) {u v : K}
    (hu : u ^ ((2 ^ r) ^ 2 + 2 ^ r + 1) = 1)
    (hv : v ^ ((2 ^ r) ^ 2 + 2 ^ r + 1) = 1)
    (hrel : (u + u⁻¹) + 1 = v + v⁻¹) :
    (u = 1 ∧ orderOf v = 3) ∨ (v = 1 ∧ orderOf u = 3) := by
  let q := 2 ^ r
  let a := reciprocalSum u
  let b := a ^ q
  let c := b ^ q
  let T := a + b + c
  change a + 1 = reciprocalSum v at hrel
  have hF (x y : K) : (x + y) ^ q = x ^ q + y ^ q := add_pow_char_pow x y 2 r
  have ⟨hN, hcycle⟩ := cubic_norm_data r hu
  change a * b * c = T ^ 2 at hN
  change c ^ q = a at hcycle
  have hT : T ^ q = T := by
    change (a + b + c) ^ q = a + b + c
    rw [hF, hF, hcycle]
    change b + c + a = a + b + c
    ring
  have hshift : (a + 1) * (b + 1) * (c + 1) = T ^ 2 + 1 := by
    have h := (cubic_norm_data r hv).1
    change reciprocalSum v * (reciprocalSum v) ^ q * ((reciprocalSum v) ^ q) ^ q =
      (reciprocalSum v + (reciprocalSum v) ^ q + ((reciprocalSum v) ^ q) ^ q) ^ 2 at h
    simp only [← hrel, hF, one_pow] at h
    have hsum : (a + 1) + (b + 1) + (c + 1) = T + 1 := by
      rw [add_add_add_comm a 1 b 1, CharTwo.add_self_eq_zero, add_zero]
      simp only [T, add_assoc]
    rw [hsum, CharTwo.add_sq, one_pow] at h
    exact h
  have hE : a * b + a * c + b * c = T := by
    apply CharTwo.add_eq_zero.mp
    dsimp only [T] at hN hshift ⊢
    linear_combination hshift - hN
  -- The cubic with roots a, b and c factors as (Z + T)(Z² + T).
  have hfactor : (a + T) * (a ^ 2 + T) = 0 := by
    calc
      _ = a ^ 3 + T * a ^ 2 + (a * b + a * c + b * c) * a + a * b * c := by
        rw [hE, hN]
        ring
      _ = (a + a) * (a + b) * (a + c) := by dsimp only [T]; ring
      _ = 0 := by rw [CharTwo.add_self_eq_zero, zero_mul, zero_mul]
  have ha : a ^ q = a := by
    rcases mul_eq_zero.mp hfactor with h | h
    · have he := CharTwo.add_eq_zero.mp h
      rw [he, hT]
    · have he := CharTwo.add_eq_zero.mp h
      apply CharTwo.sq_injective
      change (a ^ q) ^ 2 = a ^ 2
      rw [pow_right_comm, he, hT]
  have ha01 : a = 0 ∨ a = 1 := by
    change a * a ^ q * (a ^ q) ^ q = (a + a ^ q + (a ^ q) ^ q) ^ 2 at hN
    simp only [ha, CharTwo.add_self_eq_zero, zero_add] at hN
    have : a ^ 2 * (a - 1) = 0 := by linear_combination hN
    exact (mul_eq_zero.mp this).imp sq_eq_zero_iff.mp sub_eq_zero.mp
  have hu0 : u ≠ 0 := by rintro rfl; simp at hu
  have hv0 : v ≠ 0 := by rintro rfl; simp at hv
  rcases ha01 with ha0 | ha1
  · exact Or.inl ⟨(reciprocalSum_eq_zero_iff hu0).mp ha0,
      orderOf_eq_three_of_reciprocalSum_eq_one (by rw [← hrel, ha0, zero_add])⟩
  · exact Or.inr ⟨(reciprocalSum_eq_zero_iff hv0).mp
      (by rw [← hrel, ha1, CharTwo.add_self_eq_zero]),
      orderOf_eq_three_of_reciprocalSum_eq_one ha1⟩

private theorem two_factor_norm_law (t : ℕ) {u : K} :
    let q := 2 ^ (2 * t + 1)
    let s := 2 ^ (t + 1)
    (u ^ (q + 1 - s) = 1 ∨ u ^ (q + 1 + s) = 1) →
    let a := reciprocalSum u
    a * a ^ q = (a + a ^ q) ^ s := by
  intro q s hu a
  have hup : u ^ (q ^ 2 + 1) = 1 := by
    rw [← two_factor_mul t]
    rcases hu with h | h
    · rw [pow_mul, h, one_pow]
    · rw [pow_mul', h, one_pow]
  have hu0 : u ≠ 0 := by
    intro he
    rw [he, zero_pow (by omega)] at hup
    exact zero_ne_one hup
  have hqq : (u ^ q) ^ q = u⁻¹ := by
    apply (mul_eq_one_iff_eq_inv₀ hu0).mp
    rw [← pow_mul, ← pow_succ, ← pow_two, hup]
  have hsign : u * u ^ q = u ^ s ∨ u * u ^ q = (u ^ s)⁻¹ := by
    rw [← pow_succ']
    rcases hu with h | h
    · left
      rw [← pow_sub_mul_pow _ (two_factor_shift_le t), h, one_mul]
    · right
      apply (mul_eq_one_iff_eq_inv₀ (pow_ne_zero _ hu0)).mp
      rw [← pow_add, h]
  have hsum : reciprocalSum (u * u ^ q) = a ^ s := by
    rcases hsign with h | h
    · rw [h]
      exact reciprocalSum_frobenius u (t + 1)
    · rw [h, show reciprocalSum ((u ^ s)⁻¹) = reciprocalSum (u ^ s) by
        simp only [reciprocalSum, inv_inv, add_comm]]
      exact reciprocalSum_frobenius u (t + 1)
  have hsum' : reciprocalSum (u ^ q * u⁻¹) = (a ^ q) ^ s := by
    calc
      _ = reciprocalSum ((u * u ^ q) ^ q) := by rw [mul_pow, hqq]
      _ = (reciprocalSum (u * u ^ q)) ^ q := reciprocalSum_frobenius _ (2 * t + 1)
      _ = _ := by rw [hsum, pow_right_comm]
  calc
    a * a ^ q = reciprocalSum (u * u ^ q) + reciprocalSum (u ^ q * u⁻¹) := by
      change reciprocalSum u * (reciprocalSum u) ^ q = _
      rw [← reciprocalSum_frobenius u (2 * t + 1)]
      simp only [reciprocalSum, mul_inv, inv_inv]
      ring
    _ = (a + a ^ q) ^ s := by
      rw [hsum, hsum']
      exact (add_pow_char_pow a (a ^ q) 2 (t + 1)).symm

/-- For `q = 2^(2t+1)` and `s = 2^(t+1)`, a pair from the two
root-of-unity groups of sizes `q + 1 ± s` with reciprocal sums differing
by one must have first coordinate of order five. -/
theorem two_factor_exclusion (t : ℕ) {u v : K} :
    let q := 2 ^ (2 * t + 1)
    let s := 2 ^ (t + 1)
    (u ^ (q + 1 - s) = 1 ∨ u ^ (q + 1 + s) = 1) →
    (v ^ (q + 1 - s) = 1 ∨ v ^ (q + 1 + s) = 1) →
    (u + u⁻¹) + 1 = v + v⁻¹ →
    orderOf u = 5 := by
  intro q s hu hv hrel
  let a := reciprocalSum u
  change a + 1 = reciprocalSum v at hrel
  have ha : a * a ^ q = (a + a ^ q) ^ s := two_factor_norm_law t hu
  have hb : (a + 1) * (a + 1) ^ q = ((a + 1) + (a + 1) ^ q) ^ s := by
    rw [hrel]
    exact two_factor_norm_law t hv
  have hF : (a + 1) ^ q = a ^ q + 1 := by
    simpa only [one_pow] using add_pow_char_pow a 1 2 (2 * t + 1)
  have htShift : (a + 1) + (a + 1) ^ q = a + a ^ q := by
    rw [hF, add_add_add_comm, CharTwo.add_self_eq_zero, add_zero]
  rw [htShift, ← ha, hF] at hb
  have ht : a + a ^ q = 1 := by
    apply CharTwo.add_eq_zero.mp
    linear_combination hb
  have hn : a * a ^ q = 1 := by rw [ha, ht, one_pow]
  have hqa : a ^ q = a + 1 := by
    rw [add_comm a 1, CharTwo.add_eq_iff_eq_add.symm, add_comm, ht]
  have hquad : a ^ 2 + a + 1 = 0 := by
    rw [hqa, mul_add, mul_one, ← pow_two] at hn
    exact CharTwo.add_eq_zero.mpr hn
  have hu0 : u ≠ 0 := by
    intro he
    simp [a, reciprocalSum, he] at hquad
  have hpoly : u ^ 4 + u ^ 3 + u ^ 2 + u + 1 = 0 := by
    calc
      _ = u ^ 2 * (a ^ 2 + a + 1) := by
        dsimp only [a, reciprocalSum]
        rw [CharTwo.add_sq]
        field_simp
        ring
      _ = 0 := by rw [hquad, mul_zero]
  have : Fact (Nat.Prime 5) := ⟨Nat.prime_five⟩
  apply orderOf_eq_prime (p := 5)
  · linear_combination (u - 1) * hpoly
  · intro he
    simp [a, reciprocalSum, he, CharTwo.add_self_eq_zero] at hquad

end CharTwo

open Polynomial GridFibonacci

theorem nullitySquare_sub_one_eq_zero_of_no_five_term {N : ℕ} (hN : Odd N)
    (hexclude : ∀ u v : AlgebraicClosure (ZMod 2), u ≠ 1 → v ≠ 1 →
      u ^ N = 1 → v ^ N = 1 → (u + u⁻¹) + 1 = v + v⁻¹ → False) :
    nullitySquare (N - 1) = 0 := by
  rw [nullitySquare_eq_fibonacci_gcd_degree]
  by_contra h
  obtain ⟨u, v, hu, hv, hup, hvp, hrel⟩ :=
    exists_root_pair_of_gcdDegree_pos (AlgebraicClosure (ZMod 2)) hN (Nat.pos_of_ne_zero h)
  exact hexclude u v hu hv hup hvp hrel

/-- The cubic factor containing the entire prime power. -/
theorem exists_cubic_factor_of_three_dvd_orderOf {p k : ℕ}
    (hp : p.Prime) (hpgt : 3 < p) (hthree : 3 ∣ orderOf (2 : ZMod p)) (hk : 0 < k) :
    ∃ r : ℕ, p ^ k ∣ (2 ^ r) ^ 2 + 2 ^ r + 1 := by
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  obtain ⟨d, hd⟩ := hthree
  have hdpos : 0 < d := by have := two_order_pos hp hodd; omega
  let l := p ^ (k - padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
  let r := d * l
  let q : ℕ := 2 ^ r
  have hord : orderOf (2 : ZMod (p ^ k)) = 3 * r := by
    have h := orderOf_two_mod_prime_pow hp hodd hk
    change _ = orderOf (2 : ZMod p) * l at h
    rw [h, hd, mul_assoc]
  have hnot : ¬p ∣ q - 1 := by
    change ¬p ∣ 2 ^ r - 1
    rw [← zmod_two_pow_eq_one_iff, ← orderOf_dvd_iff_pow_eq_one, hd]
    intro h
    rw [mul_comm 3 d] at h
    have hl : 3 ∣ l := (Nat.mul_dvd_mul_iff_left hdpos).mp h
    exact (ne_of_lt hpgt) ((Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp
      (Nat.prime_three.dvd_of_dvd_pow hl))
  have hdiv : p ^ k ∣ q ^ 3 - 1 := by
    have hpow : (2 : ZMod (p ^ k)) ^ (r * 3) = 1 := by
      rw [mul_comm r 3, ← hord, pow_orderOf_eq_one]
    simpa only [q, pow_mul] using (zmod_two_pow_eq_one_iff _ _).mp hpow
  have hfactor : (q - 1) * (q ^ 2 + q + 1) = q ^ 3 - 1 := by
    rw [Nat.sub_mul, one_mul]
    have h : q * (q ^ 2 + q + 1) + 1 = q ^ 3 + (q ^ 2 + q + 1) := by ring
    omega
  exact ⟨r, ((hp.coprime_iff_not_dvd.mpr hnot).pow_left k).dvd_of_dvd_mul_left
    (hfactor ▸ hdiv)⟩

/-- If `p > 3` and the order of two modulo `p` is a multiple of three, the
cubic exclusion rules out every relation `(u + u⁻¹) + 1 = v + v⁻¹` between
`p^k`-th roots of unity (`k > 0`) in a field of characteristic two. -/
theorem not_five_term_of_three_dvd_orderOf {K : Type*} [Field K] [CharP K 2] {p k : ℕ}
    (hp : p.Prime) (hpgt : 3 < p) (hthree : 3 ∣ orderOf (2 : ZMod p)) (hk : 0 < k)
    {u v : K} (hup : u ^ (p ^ k) = 1) (hvp : v ^ (p ^ k) = 1)
    (hrel : (u + u⁻¹) + 1 = v + v⁻¹) : False := by
  obtain ⟨r, hdiv'⟩ := exists_cubic_factor_of_three_dvd_orderOf hp hpgt hthree hk
  let q := 2 ^ r
  have hpow {z : K} (hz : z ^ (p ^ k) = 1) : z ^ (q ^ 2 + q + 1) = 1 :=
    orderOf_dvd_iff_pow_eq_one.mp ((orderOf_dvd_of_pow_eq_one hz).trans hdiv')
  have hnot_three {z : K} (hz : z ^ (p ^ k) = 1) (h3 : orderOf z = 3) : False := by
    have h3div : 3 ∣ p ^ k := h3 ▸ orderOf_dvd_of_pow_eq_one hz
    exact (ne_of_lt hpgt) ((Nat.prime_dvd_prime_iff_eq Nat.prime_three hp).mp
      (Nat.prime_three.dvd_of_dvd_pow h3div))
  rcases cubic_exclusion r (hpow hup) (hpow hvp) hrel with ⟨_, hv3⟩ | ⟨_, hu3⟩
  · exact hnot_three hvp hv3
  · exact hnot_three hup hu3

/-- If `p > 3` and the order of two modulo `p` is a multiple of three,
the cubic exclusion gives zero nullity at every positive prime-power index. -/
theorem nullitySquare_prime_pow_eq_zero_of_three_dvd_orderOf {p k : ℕ}
    (hp : p.Prime) (hpgt : 3 < p) (hthree : 3 ∣ orderOf (2 : ZMod p)) (hk : 0 < k) :
    nullitySquare (p ^ k - 1) = 0 :=
  nullitySquare_sub_one_eq_zero_of_no_five_term (Odd.pow (hp.odd_of_ne_two (by omega)))
    fun _ _ _ _ hup hvp hrel => not_five_term_of_three_dvd_orderOf hp hpgt hthree hk hup hvp hrel

/-- The prime power divides one of the two coprime factors of `q² + 1`. -/
theorem exists_two_factor_of_orderOf_eq_four_mul {p k r : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hr : Odd r)
    (horder : orderOf (2 : ZMod p) = 4 * r) (hk : 0 < k) :
    ∃ t : ℕ, let q := 2 ^ (2 * t + 1)
             let s := 2 ^ (t + 1)
             p ^ k ∣ q ^ 2 + 1 ∧ (p ^ k ∣ q + 1 - s ∨ p ^ k ∣ q + 1 + s) := by
  let l := p ^ (k - padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
  have hl : Odd (r * l) := hr.mul (Odd.pow hodd)
  obtain ⟨t, ht⟩ := hl
  have hord : orderOf (2 : ZMod (p ^ k)) = 4 * (2 * t + 1) := by
    have h := orderOf_two_mod_prime_pow hp hodd hk
    change _ = orderOf (2 : ZMod p) * l at h
    rw [h, horder, mul_assoc, ht]
  have heven : Even (orderOf (2 : ZMod (p ^ k))) := by
    rw [hord]
    exact ⟨2 * (2 * t + 1), by omega⟩
  have hpow : (2 : ZMod (p ^ k)) ^ (2 * (2 * t + 1)) = -1 := by
    have h := two_pow_half_order_eq_neg_one hp hodd hk heven
    rw [hord, show 4 * (2 * t + 1) / 2 = 2 * (2 * t + 1) by omega] at h
    exact h
  let q : ℕ := 2 ^ (2 * t + 1)
  let s : ℕ := 2 ^ (t + 1)
  have hdiv : p ^ k ∣ q ^ 2 + 1 := by
    have h := (zmod_two_pow_eq_neg_one_iff _ _).mp hpow
    rw [mul_comm 2 (2 * t + 1), pow_mul] at h
    exact h
  refine ⟨t, hdiv, ?_⟩
  rw [← two_factor_mul t] at hdiv
  change p ^ k ∣ (q + 1 - s) * (q + 1 + s) at hdiv
  by_cases hminus : p ∣ q + 1 - s
  · have hplus : ¬p ∣ q + 1 + s := by
      intro h
      have hle : s ≤ q + 1 := two_factor_shift_le t
      have hdiff : q + 1 + s - (q + 1 - s) = 2 ^ (t + 2) := by
        rw [pow_succ']
        change _ = 2 * s
        omega
      have hp2 : p ≠ 2 := fun he => (by decide : ¬Odd 2) (he ▸ hodd)
      exact hp2 ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp
        (hp.dvd_of_dvd_pow (hdiff ▸ Nat.dvd_sub h hminus)))
    exact Or.inl (((hp.coprime_iff_not_dvd.mpr hplus).pow_left k).dvd_of_dvd_mul_right hdiv)
  · exact Or.inr (((hp.coprime_iff_not_dvd.mpr hminus).pow_left k).dvd_of_dvd_mul_left hdiv)

/-- If the order of two modulo an odd prime other than five is four times an
odd number, the two-factor exclusion rules out every relation
`(u + u⁻¹) + 1 = v + v⁻¹` between `p^k`-th roots of unity (`k > 0`) in a field
of characteristic two. -/
theorem not_five_term_of_orderOf_eq_four_mul {K : Type*} [Field K] [CharP K 2] {p k r : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hp5 : p ≠ 5) (hr : Odd r)
    (horder : orderOf (2 : ZMod p) = 4 * r) (hk : 0 < k)
    {u v : K} (hup : u ^ (p ^ k) = 1) (hvp : v ^ (p ^ k) = 1)
    (hrel : (u + u⁻¹) + 1 = v + v⁻¹) : False := by
  obtain ⟨t, _, hchoose⟩ := exists_two_factor_of_orderOf_eq_four_mul hp hodd hr horder hk
  let q := 2 ^ (2 * t + 1)
  let s := 2 ^ (t + 1)
  have hpow' {z : K} (hz : z ^ (p ^ k) = 1) :
      z ^ (q + 1 - s) = 1 ∨ z ^ (q + 1 + s) = 1 := by
    simpa only [← orderOf_dvd_iff_pow_eq_one] using
      hchoose.imp ((orderOf_dvd_of_pow_eq_one hz).trans) ((orderOf_dvd_of_pow_eq_one hz).trans)
  have hu5 := two_factor_exclusion t (hpow' hup) (hpow' hvp) hrel
  have h5div : 5 ∣ p ^ k := hu5 ▸ orderOf_dvd_of_pow_eq_one hup
  exact hp5 ((Nat.prime_dvd_prime_iff_eq Nat.prime_five hp).mp
    (Nat.prime_five.dvd_of_dvd_pow h5div)).symm

/-- If the order of two modulo an odd prime other than five is four times
an odd number, the two-factor exclusion gives zero nullity at every
positive prime-power index. -/
theorem nullitySquare_prime_pow_eq_zero_of_orderOf_eq_four_mul {p k r : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hp5 : p ≠ 5) (hr : Odd r)
    (horder : orderOf (2 : ZMod p) = 4 * r) (hk : 0 < k) :
    nullitySquare (p ^ k - 1) = 0 :=
  nullitySquare_sub_one_eq_zero_of_no_five_term (Odd.pow hodd)
    fun _ _ _ _ hup hvp hrel =>
      not_five_term_of_orderOf_eq_four_mul hp hodd hp5 hr horder hk hup hvp hrel

set_option exponentiation.threshold 364 in
private theorem orderOf_two_1093 : orderOf (2 : ZMod 1093) = 364 := by
  apply orderOf_eq_of_pow_and_pow_div_prime (by decide)
  · exact (zmod_two_pow_eq_one_iff _ _).mpr (by decide)
  · intro l hl hdiv
    have hfac : l ∣ (2 * 2) * (7 * 13) := hdiv
    have hcases : l = 2 ∨ l = 7 ∨ l = 13 := by
      simpa only [hl.dvd_mul, Nat.prime_dvd_prime_iff_eq hl Nat.prime_two,
        Nat.prime_dvd_prime_iff_eq hl (by decide : Nat.Prime 7),
        Nat.prime_dvd_prime_iff_eq hl (by decide : Nat.Prime 13), or_self] using hfac
    rcases hcases with rfl | rfl | rfl <;>
      exact (zmod_two_pow_eq_one_iff _ _).not.mpr (by decide)

set_option exponentiation.threshold 1755 in
private theorem orderOf_two_3511 : orderOf (2 : ZMod 3511) = 1755 := by
  apply orderOf_eq_of_pow_and_pow_div_prime (by decide)
  · exact (zmod_two_pow_eq_one_iff _ _).mpr (by decide)
  · intro l hl hdiv
    have hfac : l ∣ (3 * (3 * 3)) * (5 * 13) := hdiv
    have hcases : l = 3 ∨ l = 5 ∨ l = 13 := by
      simpa only [hl.dvd_mul, Nat.prime_dvd_prime_iff_eq hl Nat.prime_three,
        Nat.prime_dvd_prime_iff_eq hl Nat.prime_five,
        Nat.prime_dvd_prime_iff_eq hl (by decide : Nat.Prime 13), or_self] using hfac
    rcases hcases with rfl | rfl | rfl <;>
      exact (zmod_two_pow_eq_one_iff _ _).not.mpr (by decide)

/-- Corollary 4.14 (`pk-1Equalsp-1Wieferich`) of `finite_fields.tex` for
`p = 1093`, by the two-factor exclusion with `ord₁₀₉₃(2) = 4 · 91`. -/
theorem nullitySquare_1093_pow_sub_one (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (1093 ^ k - 1) = 0 :=
  nullitySquare_prime_pow_eq_zero_of_orderOf_eq_four_mul (r := 91)
    (by norm_num : Nat.Prime 1093) (by decide) (by decide) (by decide) orderOf_two_1093 hk

/-- Corollary 4.14 (`pk-1Equalsp-1Wieferich`) of `finite_fields.tex` for
`p = 3511`, by the cubic exclusion with `3 ∣ ord₃₅₁₁(2) = 1755`. -/
theorem nullitySquare_3511_pow_sub_one (k : ℕ) (hk : 1 ≤ k) :
    nullitySquare (3511 ^ k - 1) = 0 :=
  nullitySquare_prime_pow_eq_zero_of_three_dvd_orderOf (by norm_num : Nat.Prime 3511)
    (by decide) (by rw [orderOf_two_3511]; decide) hk

end LightsOutNumberTheory
