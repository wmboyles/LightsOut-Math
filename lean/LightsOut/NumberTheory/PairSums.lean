import Mathlib.Tactic.ComputeDegree
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.ReduceModChar
import LightsOut.NumberTheory.PrimePowerStabilization

/-! The slope-independent pair-sum bound on the characteristic-two trace curve
`1 + x + x⁻¹ + y + y⁻¹ = 0` (`tex/ai_gen/prime_power_endpoint/pair_sums.tex`),
and its square-root signed-order consequence `ρ₂(p)² < p` for prime mad numbers. -/

namespace LightsOutNumberTheory

section TraceCurveProduct

open Polynomial

private theorem add_inv_ne_zero_of_ne_one {K : Type*} [Field K] [CharP K 2]
    {z : K} (hz0 : z ≠ 0) (hz1 : z ≠ 1) : z + z⁻¹ ≠ 0 := by
  intro h
  have he : z = z⁻¹ := CharTwo.add_eq_zero.mp h
  apply hz1
  apply CharTwo.sq_injective
  calc
    z ^ 2 = z * z := pow_two z
    _ = z * z⁻¹ := congrArg (z * ·) he
    _ = 1 ^ 2 := by rw [mul_inv_cancel₀ hz0, one_pow]

/-- Eliminating `y` from `(x + x⁻¹) + (y + y⁻¹) = 1` and
`(A x⁻¹ + A⁻¹ x) + (B y⁻¹ + B⁻¹ y) = 1` when `B ≠ 1` yields a nonzero quartic in
`x` that determines `y` uniquely, bounding any finite solution set by `4`. -/
private theorem card_traceCurve_mul_le_four_of_ne_one {K : Type*} [Field K] [CharP K 2]
    (A : K) {B : K} (hB0 : B ≠ 0) (hB1 : B ≠ 1)
    (S : Finset (K × K))
    (hS : ∀ p ∈ S, p.1 ≠ 0 ∧ p.2 ≠ 0 ∧
      (p.1 + p.1⁻¹) + (p.2 + p.2⁻¹) = 1 ∧
      (A * p.1⁻¹ + A⁻¹ * p.1) + (B * p.2⁻¹ + B⁻¹ * p.2) = 1) :
    S.card ≤ 4 := by
  classical
  let d : K := B + B⁻¹
  have hd : d ≠ 0 := add_inv_ne_zero_of_ne_one hB0 hB1
  let P : K[X] :=
    C (A⁻¹ ^ 2 + A⁻¹ * d + 1) * X ^ 4 +
    C ((A⁻¹ + 1) * d) * X ^ 3 +
    C ((A⁻¹ + 1 + A) * d + d ^ 2) * X ^ 2 +
    C ((A + 1) * d) * X ^ 1 +
    C (1 + A * d + A ^ 2)
  have hP_deg : P.natDegree ≤ 4 := by
    dsimp only [P]
    compute_degree
  have hP0 : P ≠ 0 := by
    by_cases hA1 : A = 1
    · intro h0
      have hc4 : P.coeff 4 = 0 := by rw [h0, coeff_zero]
      dsimp only [P] at hc4
      simp only [coeff_add, coeff_C_mul, coeff_X_pow, coeff_C,
        ite_true, show ¬(4 = 3) by decide, show ¬(4 = 2) by decide,
        show ¬(4 = 1) by decide, show ¬(4 = 0) by decide, ite_false,
        mul_one, mul_zero, add_zero, hA1, inv_one, one_pow, one_mul] at hc4
      rw [add_right_comm, CharTwo.add_self_eq_zero, zero_add] at hc4
      exact hd hc4
    · intro h0
      have hc3 : P.coeff 3 = 0 := by rw [h0, coeff_zero]
      dsimp only [P] at hc3
      simp only [coeff_add, coeff_C_mul, coeff_X_pow, coeff_C,
        ite_true, show ¬(3 = 4) by decide, show ¬(3 = 2) by decide,
        show ¬(3 = 1) by decide, show ¬(3 = 0) by decide, ite_false,
        mul_one, mul_zero, add_zero, zero_add] at hc3
      have hAinv1 : A⁻¹ + 1 ≠ 0 := fun h =>
        hA1 (inv_eq_one.mp (CharTwo.add_eq_zero.mp h))
      exact mul_ne_zero hAinv1 hd hc3
  have hsol : ∀ p ∈ S, p.1 ∈ P.roots.toFinset ∧
      p.2 = (B * (1 + p.1 + p.1⁻¹) + (1 + A * p.1⁻¹ + A⁻¹ * p.1)) * d⁻¹ := by
    intro p hp
    obtain ⟨hx0, hy0, h1, h2⟩ := hS p hp
    set x := p.1
    set y := p.2
    let u : K := 1 + x + x⁻¹
    let v : K := 1 + A * x⁻¹ + A⁻¹ * x
    have hyu : y + y⁻¹ = u := by
      dsimp only [u]
      rw [← h1]
      ring_nf
      reduce_mod_char!
    have hyv : B * y⁻¹ + B⁻¹ * y = v := by
      dsimp only [v]
      rw [← h2]
      ring_nf
      reduce_mod_char!
    have hdy : d * y = B * u + v := by
      calc
        (B + B⁻¹) * y = B * (y + y⁻¹) + (B * y⁻¹ + B⁻¹ * y) := by
          ring_nf
          reduce_mod_char!
        _ = B * u + v := by rw [hyu, hyv]
    have hdyi : d * y⁻¹ = B⁻¹ * u + v := by
      calc
        (B + B⁻¹) * y⁻¹ = B⁻¹ * (y + y⁻¹) + (B * y⁻¹ + B⁻¹ * y) := by
          ring_nf
          reduce_mod_char!
        _ = B⁻¹ * u + v := by rw [hyu, hyv]
    have hquad : u ^ 2 + d * (u * v) + v ^ 2 + d ^ 2 = 0 := by
      have hmul : (d * y) * (d * y⁻¹) = (B * u + v) * (B⁻¹ * u + v) := by
        rw [hdy, hdyi]
      have hlhs : (d * y) * (d * y⁻¹) = d ^ 2 := by
        calc
          (d * y) * (d * y⁻¹) = d ^ 2 * (y * y⁻¹) := by ring
          _ = d ^ 2 := by rw [mul_inv_cancel₀ hy0, mul_one]
      have hrhs : (B * u + v) * (B⁻¹ * u + v) = u ^ 2 + d * (u * v) + v ^ 2 := by
        dsimp only [d]
        calc
          (B * u + v) * (B⁻¹ * u + v) =
              (B * B⁻¹) * u ^ 2 + (B + B⁻¹) * (u * v) + v ^ 2 := by ring
          _ = u ^ 2 + (B + B⁻¹) * (u * v) + v ^ 2 := by rw [mul_inv_cancel₀ hB0, one_mul]
      rw [hlhs, hrhs] at hmul
      exact CharTwo.add_eq_zero.mpr hmul.symm
    have hxu : x * u = x ^ 2 + x + 1 := by
      dsimp only [u]
      rw [mul_add, mul_add, mul_one, mul_inv_cancel₀ hx0]
      ring
    have hxv : x * v = A⁻¹ * x ^ 2 + x + A := by
      dsimp only [v]
      calc
        x * (1 + A * x⁻¹ + A⁻¹ * x) = x + A * (x * x⁻¹) + A⁻¹ * x ^ 2 := by ring
        _ = A⁻¹ * x ^ 2 + x + A := by rw [mul_inv_cancel₀ hx0, mul_one]; ring
    have hPeval : P.eval x = 0 := by
      dsimp only [P]
      simp only [eval_add, eval_mul, eval_pow, eval_C, eval_X, pow_one]
      calc
        (A⁻¹ ^ 2 + A⁻¹ * d + 1) * x ^ 4 + (A⁻¹ + 1) * d * x ^ 3 +
            ((A⁻¹ + 1 + A) * d + d ^ 2) * x ^ 2 + (A + 1) * d * x + (1 + A * d + A ^ 2) =
          (x ^ 2 + x + 1) ^ 2 + d * ((x ^ 2 + x + 1) * (A⁻¹ * x ^ 2 + x + A)) +
            (A⁻¹ * x ^ 2 + x + A) ^ 2 + d ^ 2 * x ^ 2 := by
          ring_nf
          reduce_mod_char!
        _ = (x * u) ^ 2 + d * ((x * u) * (x * v)) + (x * v) ^ 2 + d ^ 2 * x ^ 2 := by
          rw [← hxu, ← hxv]
        _ = x ^ 2 * (u ^ 2 + d * (u * v) + v ^ 2 + d ^ 2) := by ring
        _ = 0 := by rw [hquad, mul_zero]
    have hy_eq : y = (B * u + v) * d⁻¹ := by
      calc
        y = y * (d * d⁻¹) := by rw [mul_inv_cancel₀ hd, mul_one]
        _ = (d * y) * d⁻¹ := by ring
        _ = (B * u + v) * d⁻¹ := by rw [hdy]
    refine ⟨?_, hy_eq⟩
    rwa [Multiset.mem_toFinset, mem_roots hP0, IsRoot.def]
  have hcard : S.card ≤ P.roots.toFinset.card := by
    refine Finset.card_le_card_of_injOn Prod.fst (fun p hp => (hsol p hp).1) ?_
    intro p₁ hp₁ p₂ hp₂ hfst
    apply Prod.ext hfst
    rw [(hsol p₁ hp₁).2, (hsol p₂ hp₂).2, hfst]
  exact hcard.trans ((Multiset.toFinset_card_le _).trans (P.card_roots'.trans hP_deg))

/-- Lemma 1 (`lem:product`) of `pair_sums.tex` in ordered form: for any
`(A, B) ≠ (1, 1)` in `(Kˣ)²`, at most four points `(x, y)` on the trace curve
`1 + x + x⁻¹ + y + y⁻¹ = 0` satisfy `(A x⁻¹, B y⁻¹)` also on the trace curve. -/
theorem card_traceCurve_mul_le_four {K : Type*} [Field K] [CharP K 2]
    {A B : K} (hA0 : A ≠ 0) (hB0 : B ≠ 0) (hne : (A, B) ≠ (1, 1))
    (S : Finset (K × K))
    (hS : ∀ p ∈ S, p.1 ≠ 0 ∧ p.2 ≠ 0 ∧
      (p.1 + p.1⁻¹) + (p.2 + p.2⁻¹) = 1 ∧
      (A * p.1⁻¹ + A⁻¹ * p.1) + (B * p.2⁻¹ + B⁻¹ * p.2) = 1) :
    S.card ≤ 4 := by
  classical
  by_cases hB1 : B = 1
  · have hA1 : A ≠ 1 := fun h => hne (Prod.ext h hB1)
    let S' := S.image Prod.swap
    have hcard : S.card = S'.card := by
      symm
      exact Finset.card_image_of_injective S Prod.swap_injective
    rw [hcard]
    refine card_traceCurve_mul_le_four_of_ne_one B hA0 hA1 S' ?_
    intro q hq
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hq
    obtain ⟨hx0, hy0, h1, h2⟩ := hS p hp
    exact ⟨hy0, hx0, by rw [add_comm]; exact h1, by rw [add_comm]; exact h2⟩
  · exact card_traceCurve_mul_le_four_of_ne_one A hB0 hB1 S hS

end TraceCurveProduct

section SignedResiduePairSums

private theorem even_card_of_involution_no_fixed {α : Type*} :
    ∀ n : ℕ, ∀ S : Finset α, S.card = n → ∀ f : α → α,
      (∀ x ∈ S, f x ∈ S) → (∀ x ∈ S, f (f x) = x) → (∀ x ∈ S, f x ≠ x) → Even S.card
  | 0, S, hcard, _, _, _, _ => by
    rw [hcard]
    exact ⟨0, rfl⟩
  | n + 1, S, hcard, f, hmem, hinv, hne => by
    classical
    have hne_emp : S.Nonempty := Finset.card_pos.mp (by omega)
    obtain ⟨x, hx⟩ := hne_emp
    let y := f x
    have hy : y ∈ S := hmem x hx
    have hxy : y ≠ x := hne x hx
    have hy_er : y ∈ S.erase x := Finset.mem_erase.mpr ⟨hxy, hy⟩
    let S' := (S.erase x).erase y
    have hcard_er1 : (S.erase x).card + 1 = S.card := Finset.card_erase_add_one hx
    have hcard_er2 : S'.card + 1 = (S.erase x).card := Finset.card_erase_add_one hy_er
    have hm : ∃ m, n = m + 1 := ⟨S'.card, by omega⟩
    obtain ⟨m, rfl⟩ := hm
    have hcard' : S'.card = m := by omega
    have hmem' : ∀ z ∈ S', f z ∈ S' := by
      intro z hz
      have hz1 : z ≠ y ∧ z ∈ S.erase x := Finset.mem_erase.mp hz
      have hz2 : z ≠ x ∧ z ∈ S := Finset.mem_erase.mp hz1.2
      refine Finset.mem_erase.mpr ⟨?_, Finset.mem_erase.mpr ⟨?_, hmem z hz2.2⟩⟩
      · intro hfy
        apply hz2.1
        calc
          z = f (f z) := (hinv z hz2.2).symm
          _ = f y := congrArg f hfy
          _ = x := hinv x hx
      · intro hfx
        exact hz1.1 (by rw [← hinv z hz2.2, hfx])
    have hsub : ∀ z ∈ S', z ∈ S := fun z hz =>
      (Finset.mem_erase.mp (Finset.mem_erase.mp hz).2).2
    have hev := even_card_of_involution_no_fixed m S' hcard' f hmem'
      (fun z hz => hinv z (hsub z hz)) (fun z hz => hne z (hsub z hz))
    rw [hcard, ← hcard']
    exact hev.add (by decide : Even 2)

private theorem zmod_pow_add {K : Type*} [Field K] {M : ℕ} [NeZero M] {z : K}
    (hzM : z ^ M = 1) (a b : ZMod M) :
    z ^ (a + b).val = z ^ a.val * z ^ b.val := by
  rw [ZMod.val_add, ← pow_add]
  have hdiv : z ^ (a.val + b.val) =
      z ^ ((a.val + b.val) % M + M * ((a.val + b.val) / M)) := by
    rw [Nat.mod_add_div]
  rw [hdiv, pow_add, pow_mul, hzM, one_pow, mul_one]

private theorem zmod_pow_neg {K : Type*} [Field K] {M : ℕ} [NeZero M] {z : K}
    (hz0 : z ≠ 0) (hzM : z ^ M = 1) (a : ZMod M) :
    z ^ (-a).val = (z ^ a.val)⁻¹ := by
  apply (mul_eq_one_iff_eq_inv₀ (pow_ne_zero _ hz0)).mp
  rw [← zmod_pow_add hzM (-a) a, neg_add_cancel, ZMod.val_zero, pow_zero]

private theorem zmod_pow_sub {K : Type*} [Field K] {M : ℕ} [NeZero M] {z : K}
    (hz0 : z ≠ 0) (hzM : z ^ M = 1) (a b : ZMod M) :
    z ^ (a - b).val = z ^ a.val * (z ^ b.val)⁻¹ := by
  rw [sub_eq_add_neg, zmod_pow_add hzM, zmod_pow_neg hz0 hzM]

private theorem zmod_pow_natCast {K : Type*} [Field K] {M : ℕ} [NeZero M] {z : K}
    (hzM : z ^ M = 1) (n : ℕ) :
    z ^ ((n : ZMod M).val) = z ^ n := by
  rw [ZMod.val_natCast]
  conv_rhs => rw [← Nat.mod_add_div n M]
  rw [pow_add, pow_mul, hzM, one_pow, mul_one]

/-- At most four ordered pairs of signed powers of two represent each
nonzero residue. The sharper bound at a signed power follows by parity. -/
def SignedPairSumBound (M : ℕ) (hodd : Odd M) : Prop :=
  let hcop := Nat.coprime_two_left.mpr hodd
  let H := signedPowerResidues M hcop
  let Hval : Finset (ZMod M) := H.image Units.val
  ∀ s : ZMod M, s ≠ 0 → (Hval.filter fun a => s - a ∈ Hval).card ≤ 4

/-- Theorem 2 (`thm:pairs`) of `pair_sums.tex` in ordered residue form: if `(ζ, η)`
lies on `1 + x + x⁻¹ + y + y⁻¹ = 0` with exact torus order `M` (`Odd M`, `1 < M`),
then for every nonzero `s : ZMod M` there are at most `4` elements `u ∈ H_M` with
`s - u ∈ H_M`. -/
theorem card_signedPowerResidues_add_eq_le {K : Type*} [Field K] [CharP K 2]
    {M : ℕ} (hM : 1 < M) (hodd : Odd M) {ζ η : K}
    (hζM : ζ ^ M = 1) (hηM : η ^ M = 1)
    (hexact : ∀ r : ℕ, ζ ^ r = 1 → η ^ r = 1 → M ∣ r)
    (hrel : (ζ + ζ⁻¹) + (η + η⁻¹) = 1) : SignedPairSumBound M hodd := by
  classical
  unfold SignedPairSumBound
  have : NeZero M := ⟨by omega⟩
  have hζ0 : ζ ≠ 0 := by rintro rfl; simp [zero_pow (by omega : M ≠ 0)] at hζM
  have hη0 : η ≠ 0 := by rintro rfl; simp [zero_pow (by omega : M ≠ 0)] at hηM
  intro hcop H Hval s hs0
  let F := Hval.filter fun a => s - a ∈ Hval
  have hstep (r : ℕ) :
      (ζ ^ (2 ^ r) + (ζ ^ (2 ^ r))⁻¹) + (η ^ (2 ^ r) + (η ^ (2 ^ r))⁻¹) = 1 := by
    simp only [← inv_pow, ← add_pow_char_pow, hrel, one_pow]
  have hcurve : ∀ a ∈ Hval,
      (ζ ^ a.val + (ζ ^ a.val)⁻¹) + (η ^ a.val + (η ^ a.val)⁻¹) = 1 := by
    intro a ha
    obtain ⟨u, hu, rfl⟩ := Finset.mem_image.mp ha
    obtain ⟨r, hr | hr⟩ := (mem_signedPowerResidues_iff hcop u).mp hu
    · have hval : (u : ZMod M) = ((2 ^ r : ℕ) : ZMod M) := by
        rw [hr, Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime, Nat.cast_pow, Nat.cast_ofNat]
      rw [hval, zmod_pow_natCast hζM, zmod_pow_natCast hηM]
      exact hstep r
    · have hval : (u : ZMod M) = -((2 ^ r : ℕ) : ZMod M) := by
        rw [hr, Units.val_neg, Units.val_pow_eq_pow_val, ZMod.coe_unitOfCoprime,
          Nat.cast_pow, Nat.cast_ofNat]
      rw [hval, zmod_pow_neg hζ0 hζM, zmod_pow_neg hη0 hηM, inv_inv, inv_inv,
        zmod_pow_natCast hζM, zmod_pow_natCast hηM, add_comm (ζ ^ (2 ^ r))⁻¹,
        add_comm (η ^ (2 ^ r))⁻¹]
      exact hstep r
  let g : ZMod M → K × K := fun a => (ζ ^ a.val, η ^ a.val)
  have hg_inj : Function.Injective g := by
    intro a b hab
    have h1 : ζ ^ a.val = ζ ^ b.val := congrArg Prod.fst hab
    have h2 : η ^ a.val = η ^ b.val := congrArg Prod.snd hab
    wlog hle : a.val ≤ b.val generalizing a b
    · exact (this hab.symm h1.symm h2.symm (by omega)).symm
    have hζd : ζ ^ (b.val - a.val) = 1 := by
      apply mul_right_cancel₀ (pow_ne_zero a.val hζ0)
      rw [← pow_add, Nat.sub_add_cancel hle, one_mul, h1]
    have hηd : η ^ (b.val - a.val) = 1 := by
      apply mul_right_cancel₀ (pow_ne_zero a.val hη0)
      rw [← pow_add, Nat.sub_add_cancel hle, one_mul, h2]
    have hdvd : M ∣ b.val - a.val := hexact _ hζd hηd
    have hlt : b.val - a.val < M := Nat.lt_of_le_of_lt (Nat.sub_le _ _) (ZMod.val_lt b)
    have hsub0 : b.val - a.val = 0 := Nat.eq_zero_of_dvd_of_lt hdvd hlt
    exact ZMod.val_injective M (by omega)
  have hgs_ne : g s ≠ (1, 1) := by
    intro h11
    have h0 : g s = g 0 := by simpa [g] using h11
    exact hs0 (hg_inj h0)
  change F.card ≤ 4
  rw [← Finset.card_image_of_injective F hg_inj]
  refine card_traceCurve_mul_le_four (pow_ne_zero _ hζ0) (pow_ne_zero _ hη0) hgs_ne
    (F.image g) ?_
  intro p hp
  obtain ⟨a, ha, rfl⟩ := Finset.mem_image.mp hp
  obtain ⟨haH, hsaH⟩ := Finset.mem_filter.mp ha
  refine ⟨pow_ne_zero _ hζ0, pow_ne_zero _ hη0, hcurve a haH, ?_⟩
  have hsub_curve := hcurve (s - a) hsaH
  rw [zmod_pow_sub hζ0 hζM, zmod_pow_sub hη0 hηM] at hsub_curve
  simpa only [g, mul_inv, inv_inv] using hsub_curve

/-- For a signed power `s`, the pair `(s/2, s/2)` is the unique fixed
point of swapping the two summands, so the ordered count is odd. -/
theorem SignedPairSumBound.card_le_three {M : ℕ} {hodd : Odd M} (h : SignedPairSumBound M hodd) :
    let hcop := Nat.coprime_two_left.mpr hodd
    let H := signedPowerResidues M hcop
    let Hval := H.image Units.val
    ∀ s : ZMod M, s ≠ 0 → s ∈ Hval → (Hval.filter fun a => s - a ∈ Hval).card ≤ 3 := by
  have : NeZero M := ⟨hodd.pos.ne'⟩
  intro hcop H Hval s hs0 hsH
  let F := Hval.filter fun a => s - a ∈ Hval
  have hle4 : F.card ≤ 4 := h s hs0
  obtain ⟨w, hw, rfl⟩ := Finset.mem_image.mp hsH
  let t := ZMod.unitOfCoprime 2 hcop
  have ht_pos : 0 < orderOf t := isOfFinOrder_of_finite t |>.orderOf_pos
  let u₀ : (ZMod M)ˣ := t ^ (orderOf t - 1) * w
  have htu₀ : t * u₀ = w := by
    dsimp only [u₀]
    rw [← mul_assoc, ← pow_succ', Nat.sub_add_cancel ht_pos, pow_orderOf_eq_one, one_mul]
  have hu₀H : u₀ ∈ H := by
    obtain ⟨r, hr | hr⟩ := (mem_signedPowerResidues_iff hcop w).mp hw
    · exact (mem_signedPowerResidues_iff hcop u₀).mpr
        ⟨orderOf t - 1 + r, Or.inl (by dsimp [u₀]; rw [hr, pow_add])⟩
    · exact (mem_signedPowerResidues_iff hcop u₀).mpr
        ⟨orderOf t - 1 + r, Or.inr (by dsimp [u₀]; rw [hr, mul_neg, pow_add])⟩
  let a₀ : ZMod M := u₀
  have h2a₀ : a₀ + a₀ = (w : ZMod M) := by
    have hval := congrArg Units.val htu₀
    simpa [t, ZMod.coe_unitOfCoprime, two_mul, a₀] using hval
  have ha₀F : a₀ ∈ F := by
    refine Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ hu₀H, ?_⟩
    rw [← h2a₀, add_sub_cancel_right]
    exact Finset.mem_image_of_mem _ hu₀H
  let invF : ZMod M → ZMod M := fun a => (w : ZMod M) - a
  have hinv_mem : ∀ a ∈ F.erase a₀, invF a ∈ F.erase a₀ := by
    intro a ha
    obtain ⟨hane, haF⟩ := Finset.mem_erase.mp ha
    obtain ⟨ha1, ha2⟩ := Finset.mem_filter.mp haF
    refine Finset.mem_erase.mpr ⟨?_, Finset.mem_filter.mpr ⟨ha2, by simpa [invF] using ha1⟩⟩
    intro heq
    apply hane
    dsimp only [invF] at heq
    have : (w : ZMod M) - a = (w : ZMod M) - a₀ := by rw [heq, ← h2a₀, add_sub_cancel_right]
    exact sub_right_injective this
  have hinv_no_fix : ∀ a ∈ F.erase a₀, invF a ≠ a := by
    intro a ha heq
    obtain ⟨hane, _⟩ := Finset.mem_erase.mp ha
    apply hane
    dsimp only [invF] at heq
    have h2 : (2 : ZMod M) * a = (2 : ZMod M) * a₀ := by
      linear_combination -heq - h2a₀
    have h2unit : IsUnit (2 : ZMod M) := (ZMod.isUnit_iff_coprime 2 M).mpr hcop
    exact h2unit.mul_left_cancel h2
  have hev : Even (F.erase a₀).card :=
    even_card_of_involution_no_fixed (F.erase a₀).card (F.erase a₀) rfl invF hinv_mem
      (fun a _ => sub_sub_self _ a) hinv_no_fix
  have hcard_er : (F.erase a₀).card + 1 = F.card := Finset.card_erase_add_one ha₀F
  obtain ⟨k, hk⟩ := hev
  change F.card ≤ 3
  omega

private theorem mem_signedPowerValues {M : ℕ} (h : Nat.Coprime 2 M) (x : ZMod M) :
    x ∈ (signedPowerResidues M h).image Units.val ↔
      ∃ r : ℕ, x = 2 ^ r ∨ x = -(2 ^ r) := by
  constructor
  · intro hx
    obtain ⟨u, hu, rfl⟩ := Finset.mem_image.mp hx
    obtain ⟨r, hr | hr⟩ := (mem_signedPowerResidues_iff h u).mp hu
    · exact ⟨r, Or.inl (by simp [hr, ZMod.coe_unitOfCoprime])⟩
    · exact ⟨r, Or.inr (by simp [hr, ZMod.coe_unitOfCoprime])⟩
  · rintro ⟨r, rfl | rfl⟩
    · exact Finset.mem_image.mpr ⟨_, (mem_signedPowerResidues_iff h _).mpr ⟨r, Or.inl rfl⟩,
        by simp [ZMod.coe_unitOfCoprime]⟩
    · exact Finset.mem_image.mpr ⟨_, (mem_signedPowerResidues_iff h _).mpr ⟨r, Or.inr rfl⟩,
        by simp [ZMod.coe_unitOfCoprime]⟩

/-- If `q = 2^r` and `(q - 1)² = 0`, then `q - 1 = q² - q = q³ - q²`.
For `q ≠ 1`, five distinct ordered addends contradict the pair-sum bound. -/
private theorem SignedPairSumBound.eq_one_of_sub_sq_zero {M : ℕ} {ho : Odd M}
    (h : SignedPairSumBound M ho) (r : ℕ) (hd : ((2 : ZMod M) ^ r - 1) ^ 2 = 0) :
    (2 : ZMod M) ^ r = 1 := by
  let q : ZMod M := 2 ^ r
  let c := Nat.coprime_two_left.mpr ho
  let H := (signedPowerResidues M c).image Units.val
  change (q - 1) ^ 2 = 0 at hd
  change q = 1
  by_contra hne
  have h2 : IsUnit (2 : ZMod M) := (ZMod.isUnit_iff_coprime 2 M).mpr c
  have ht : 2 * (q - 1) ≠ 0 := fun he =>
    hne (sub_eq_zero.mp (h2.mul_left_cancel (he.trans (mul_zero _).symm)))
  have hsq : q ^ 2 ≠ 1 := by intro he; apply ht; linear_combination he - hd
  have hqq : q ≠ q ^ 2 := by intro he; apply hne; linear_combination -he - hd
  have hfix : q * (q - 1) = q - 1 := by linear_combination hd
  have hfix2 : q ^ 2 * (q - 1) = q - 1 := by rw [pow_two, mul_assoc, hfix, hfix]
  have opp (x y : ZMod M) (hx : x * (q - 1) = q - 1) (hy : y * (q - 1) = q - 1) :
      x ≠ -y := by
    intro he
    apply ht
    linear_combination (q - 1) * he - hx - hy
  let S : Finset (ZMod M) := {q, q ^ 2, -1, -q, -(q ^ 2)}
  have hcard : S.card = 5 := by
    have h1 := one_mul (q - 1)
    simp [S, Finset.card_insert_of_notMem, Ne.symm hne, hsq.symm, hqq, opp q 1 hfix h1,
      opp q q hfix hfix, opp q (q ^ 2) hfix hfix2, opp (q ^ 2) 1 hfix2 h1,
      opp (q ^ 2) q hfix2 hfix, opp (q ^ 2) (q ^ 2) hfix2 hfix2]
  have hpow (i : ℕ) : q ^ i ∈ H ∧ -(q ^ i) ∈ H := by
    rw [show q ^ i = 2 ^ (r * i) by rw [pow_mul]]
    exact ⟨(mem_signedPowerValues c _).mpr ⟨_, Or.inl rfl⟩,
      (mem_signedPowerValues c _).mpr ⟨_, Or.inr rfl⟩⟩
  have hq : q ∈ H ∧ -q ∈ H := by simpa using hpow 1
  have hm : -1 ∈ H := by simpa using (hpow 0).2
  have hsub : S ⊆ H.filter fun x => q - 1 - x ∈ H := by
    simp only [S, Finset.insert_subset_iff, Finset.singleton_subset_iff, Finset.mem_filter]
    refine ⟨⟨hq.1, ?_⟩, ⟨(hpow 2).1, ?_⟩, ⟨hm, ?_⟩, ⟨hq.2, ?_⟩, (hpow 2).2, ?_⟩
    · rwa [show q - 1 - q = -1 by ring]
    · rw [show q - 1 - q ^ 2 = -q by linear_combination -hd]; exact hq.2
    · rw [sub_neg_eq_add, sub_add_cancel]; exact hq.1
    · rw [show q - 1 - -q = q ^ 2 by linear_combination -hd]; exact (hpow 2).1
    · rw [show q - 1 - -(q ^ 2) = q ^ 3 by linear_combination -hfix2]; exact (hpow 3).1
  have := (Finset.card_le_card hsub).trans (h _ (sub_ne_zero.mpr hne))
  omega

/-- Above the plateau, the order modulo `p^(j-1)` gives a power of two
that is `1` modulo `p^(j-1)` but not modulo `p^j`. -/
theorem SignedPairSumBound.le_wieferichDepth {p j : ℕ} (hp : p.Prime) (ho : Odd p)
    (hj : 2 ≤ j) (h : SignedPairSumBound (p ^ j) (Odd.pow ho)) :
    j ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) := by
  let r := orderOf (2 : ZMod (p ^ (j - 1)))
  have hdiv : p ^ (j - 1) ∣ 2 ^ r - 1 := (zmod_two_pow_eq_one_iff _ _).mp (pow_orderOf_eq_one _)
  have hd : p ^ j ∣ (2 ^ r - 1) ^ 2 := by
    refine Dvd.dvd.trans ?_ (pow_dvd_pow_of_dvd hdiv 2)
    rw [← pow_mul]
    exact pow_dvd_pow _ (by omega)
  rw [← ZMod.natCast_eq_zero_iff, Nat.cast_pow, Nat.cast_sub Nat.one_le_two_pow] at hd
  push_cast at hd
  have hr : 0 < r := by
    dsimp only [r]
    rw [orderOf_two_mod_prime_pow hp ho (by omega)]
    exact mul_pos (two_order_pos hp ho) (pow_pos hp.pos _)
  have hle := Nat.le_of_dvd hr (orderOf_dvd_of_pow_eq_one (h.eq_one_of_sub_sq_zero r hd))
  dsimp only [r] at hle
  rw [orderOf_two_mod_prime_pow hp ho (by omega : 0 < j),
    orderOf_two_mod_prime_pow hp ho (by omega : 0 < j - 1)] at hle
  have := (Nat.pow_le_pow_iff_right hp.one_lt).mp
    (Nat.le_of_mul_le_mul_left hle (two_order_pos hp ho))
  omega

/-- The three ordered representations of `2` with first addend `1, 4, -2`
leave no room for `(-2x, 2(x+1))` unless `x` is one of the forced cases. -/
private theorem SignedPairSumBound.not_quadratic {M : ℕ} {ho : Odd M}
    (h : SignedPairSumBound M ho) (hM : 5 < M) (r t : ℕ)
    (hplus : (2 : ZMod M) ^ r + 1 = 2 ^ t ∨ (2 : ZMod M) ^ r + 1 = -(2 ^ t)) :
    let x := (2 : ZMod M) ^ r
    x ^ 2 + x + 1 ≠ 0 ∧ x ^ 2 + 1 ≠ 0 := by
  intro x
  let c := Nat.coprime_two_left.mpr ho
  let H := (signedPowerResidues M c).image Units.val
  let F := H.filter fun a => 2 - a ∈ H
  have hn (n : ℕ) (hn : 0 < n) (hlt : n < M) : (n : ZMod M) ≠ 0 :=
    (ZMod.natCast_eq_zero_iff _ _).not.mpr (Nat.not_dvd_of_pos_of_lt hn hlt)
  have htwo : (2 : ZMod M) ≠ 0 := by exact_mod_cast hn 2 (by decide) (by omega)
  have hthree : (3 : ZMod M) ≠ 0 := by exact_mod_cast hn 3 (by decide) (by omega)
  have hfive : (5 : ZMod M) ≠ 0 := by exact_mod_cast hn 5 (by decide) (by omega)
  have hsix : (6 : ZMod M) ≠ 0 := by
    exact_mod_cast hn 6 (by decide) (by obtain ⟨k, hk⟩ := ho; omega)
  have hpow (i : ℕ) : (2 : ZMod M) ^ i ∈ H ∧ -((2 : ZMod M) ^ i) ∈ H :=
    ⟨(mem_signedPowerValues c _).mpr ⟨_, Or.inl rfl⟩,
      (mem_signedPowerValues c _).mpr ⟨_, Or.inr rfl⟩⟩
  have h2 : (2 : ZMod M) ∈ H ∧ (-2 : ZMod M) ∈ H := by simpa using hpow 1
  have h1 : (1 : ZMod M) ∈ H := by simpa using (hpow 0).1
  have h4 : (4 : ZMod M) ∈ H := by rw [show (4 : ZMod M) = 2 ^ 2 by norm_num]; exact (hpow 2).1
  have hcard : ({1, 4, -2} : Finset (ZMod M)).card = 3 := by
    refine Finset.card_eq_three.mpr ⟨1, 4, -2, ?_, ?_, ?_, rfl⟩
    · intro he; apply hthree; linear_combination -he
    · intro he; apply hthree; linear_combination he
    · intro he; apply hsix; linear_combination he
  have hsub : ({1, 4, -2} : Finset (ZMod M)) ⊆ F := by
    simp only [F, Finset.insert_subset_iff, Finset.singleton_subset_iff, Finset.mem_filter]
    rw [show (2 : ZMod M) - 1 = 1 by ring, show (2 : ZMod M) - 4 = -2 by ring,
      show (2 : ZMod M) - -2 = 4 by ring]
    exact ⟨⟨h1, h1⟩, ⟨h4, h2.2⟩, h2.2, h4⟩
  have hx : -(2 * x) ∈ F := by
    refine Finset.mem_filter.mpr ⟨by rw [← pow_succ' (2 : ZMod M) r]; exact (hpow _).2, ?_⟩
    rw [show 2 - -(2 * x) = 2 * (x + 1) by ring]
    rcases hplus with hplus | hplus
    · rw [hplus, ← pow_succ']; exact (hpow _).1
    · rw [hplus, mul_neg, ← pow_succ']; exact (hpow _).2
  rw [← Finset.eq_of_subset_of_card_le hsub ((h.card_le_three 2 htwo h2.1).trans hcard.ge),
    Finset.mem_insert, Finset.mem_insert, Finset.mem_singleton] at hx
  have hu : IsUnit (2 : ZMod M) := (ZMod.isUnit_iff_coprime 2 M).mpr c
  rcases hx with ha | ha | ha
  · constructor
    · intro he; apply hthree; linear_combination 4 * he + (2 * x + 1) * ha
    · intro he; apply hfive; linear_combination 4 * he + (2 * x - 1) * ha
  · rw [show x = -2 from hu.mul_left_cancel (by linear_combination -ha)]
    constructor <;> intro he
    · exact hthree (by linear_combination he)
    · exact hfive (by linear_combination he)
  · rw [show x = 1 from hu.mul_left_cancel (by linear_combination -ha)]
    constructor <;> intro he
    · exact hthree (by linear_combination he)
    · exact htwo (by linear_combination he)

/-- At a prospective first failure the pair-sum test alone implies the
Wieferich depth constraint and both trace–norm order restrictions. -/
theorem SignedPairSumBound.prime_power_restrictions {p j : ℕ} (hp : p.Prime) (ho : Odd p)
    (hj : 2 ≤ j) (h : SignedPairSumBound (p ^ j) (Odd.pow ho)) :
    5 < p ∧ j ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1) ∧
      ¬3 ∣ orderOf (2 : ZMod p) ∧ padicValNat 2 (orderOf (2 : ZMod p)) ≠ 2 := by
  have hc := h.le_wieferichDepth hp ho hj
  have hf := two_order_pos hp ho
  have hp5 : 5 < p := by
    have hsq : p ^ 2 ∣ 2 ^ orderOf (2 : ZMod p) - 1 :=
      (padicValNat_dvd_iff_le_of_ne_one hp.ne_one
        (Nat.sub_pos_of_lt (Nat.one_lt_pow hf.ne' (by decide))).ne').mpr (hj.trans hc)
    have hv := ((isWieferichPrime_iff_orderOf hp ho).mpr hsq).2
    by_contra! hle
    have := hp.two_le
    obtain ⟨k, hk⟩ := ho
    rcases (show p = 3 ∨ p = 5 by omega) with rfl | rfl <;> revert hv <;> decide
  have hN : 5 < p ^ j := hp5.trans_le (Nat.le_self_pow (by omega) p)
  refine ⟨hp5, hc, ?_, ?_⟩
  · intro h3
    obtain ⟨r, hr⟩ := exists_cubic_factor_of_three_dvd_orderOf hp (by omega) h3 (by omega : 0 < j)
    rw [← ZMod.natCast_eq_zero_iff] at hr
    push_cast at hr
    exact (h.not_quadratic hN r (r * 2) (Or.inr (by rw [pow_mul]; linear_combination hr))).1 hr
  · intro h2
    have h4 := (padicValNat_dvd_iff_le hf.ne').mpr h2.ge
    have h8 : ¬2 ^ 3 ∣ orderOf (2 : ZMod p) :=
      fun hd => absurd ((padicValNat_dvd_iff_le hf.ne').mp hd) (by omega)
    norm_num at h4 h8
    obtain ⟨r, hr⟩ := h4
    obtain ⟨t, hq, hs⟩ := exists_two_factor_of_orderOf_eq_four_mul hp ho
      (Nat.odd_iff.mpr (by omega)) hr (by omega : 0 < j)
    rw [← ZMod.natCast_eq_zero_iff] at hq
    push_cast at hq
    refine (h.not_quadratic hN (2 * t + 1) (t + 1) ?_).2 hq
    rcases hs with hs | hs
    · rw [← ZMod.natCast_eq_zero_iff, Nat.cast_sub (two_factor_shift_le t), sub_eq_zero] at hs
      push_cast at hs
      exact Or.inl hs
    · rw [← ZMod.natCast_eq_zero_iff] at hs
      push_cast at hs
      exact Or.inr (eq_neg_of_add_eq_zero_left hs)

/-- If the signed order is unchanged, reduction is injective on signed powers.
In particular a nonzero sum of two of them cannot reduce to zero. -/
private theorem SignedPairSumBound.lift {M N : ℕ} (hM : 1 < M) (hN : 1 < N)
    (hm : Odd M) (hn : Odd N) (hd : M ∣ N)
    (heq : signedOrder 2 M (Nat.coprime_two_left.mpr hm) =
      signedOrder 2 N (Nat.coprime_two_left.mpr hn))
    (h : SignedPairSumBound M hm) : SignedPairSumBound N hn := by
  let cm := Nat.coprime_two_left.mpr hm
  let cn := Nat.coprime_two_left.mpr hn
  let A := (signedPowerResidues N cn).image Units.val
  let B := (signedPowerResidues M cm).image Units.val
  let π := ZMod.castHom hd (ZMod M)
  have hπ : π 2 = 2 := by simpa using map_natCast π 2
  have hmap (x : ZMod N) (hx : x ∈ A) : π x ∈ B := by
    obtain ⟨r, rfl | rfl⟩ := (mem_signedPowerValues cn x).mp hx
    · exact (mem_signedPowerValues cm _).mpr ⟨r, Or.inl (by simp [hπ])⟩
    · exact (mem_signedPowerValues cm _).mpr ⟨r, Or.inr (by simp [hπ])⟩
  have himage : A.image π = B := by
    refine Finset.Subset.antisymm (Finset.image_subset_iff.mpr hmap) ?_
    intro x hx
    obtain ⟨r, rfl | rfl⟩ := (mem_signedPowerValues cm x).mp hx
    · exact Finset.mem_image.mpr ⟨2 ^ r, (mem_signedPowerValues cn _).mpr ⟨r, Or.inl rfl⟩,
        by simp [hπ]⟩
    · exact Finset.mem_image.mpr ⟨-(2 ^ r), (mem_signedPowerValues cn _).mpr ⟨r, Or.inr rfl⟩,
        by simp [hπ]⟩
  have hinj : Set.InjOn π A := by
    rw [← Finset.card_image_iff, himage]
    dsimp only [A, B]
    rw [Finset.card_image_of_injective _ Units.val_injective,
      Finset.card_image_of_injective _ Units.val_injective,
      card_signedPowerResidues hM hm, card_signedPowerResidues hN hn, heq]
  unfold SignedPairSumBound
  intro _ _ _ s hs
  let F := A.filter fun x => s - x ∈ A
  by_cases hF : F.Nonempty
  · obtain ⟨x, hx⟩ := hF
    obtain ⟨hxA, hsx⟩ := Finset.mem_filter.mp hx
    have hneg : -x ∈ A := by
      obtain ⟨r, rfl | rfl⟩ := (mem_signedPowerValues cn x).mp hxA
      · exact (mem_signedPowerValues cn _).mpr ⟨r, Or.inr rfl⟩
      · exact (mem_signedPowerValues cn _).mpr ⟨r, Or.inl (neg_neg _)⟩
    have hs' : π s ≠ 0 := by
      intro hzero
      have he : s - x = -x := hinj hsx hneg (by simp [hzero])
      exact hs (by simpa using congrArg (· + x) he)
    have hle : F.card ≤ (B.filter fun y => π s - y ∈ B).card := by
      refine Finset.card_le_card_of_injOn π ?_ (hinj.mono (Finset.filter_subset _ _))
      intro y hy
      obtain ⟨hyA, hsy⟩ := Finset.mem_filter.mp hy
      exact Finset.mem_filter.mpr ⟨hmap y hyA, by rw [← map_sub]; exact hmap _ hsy⟩
    exact hle.trans (h (π s) hs')
  · have hzero := Finset.card_eq_zero.mpr (Finset.not_nonempty_iff_eq_empty.mp hF)
    exact hzero.le.trans (Nat.zero_le _)

/-- Endpoint corollary of `pair_sums.tex`: a relation anywhere on the
plateau forces the pair-sum bound at its top, even for mixed orders. -/
theorem signedPairSumBound_of_five_term {K : Type*} [Field K] [CharP K 2] {p k : ℕ}
    (hp : p.Prime) (hodd : Odd p) (hk : 0 < k)
    (hc : k ≤ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
    {u v : K} (hu : u ^ (p ^ k) = 1) (hv : v ^ (p ^ k) = 1)
    (hrel : (u + u⁻¹) + 1 = v + v⁻¹) :
    SignedPairSumBound (p ^ k) (Odd.pow hodd) := by
  obtain ⟨j, hj, hM⟩ := (Nat.dvd_prime_pow hp).mp
    (Nat.lcm_dvd (orderOf_dvd_of_pow_eq_one hu) (orderOf_dvd_of_pow_eq_one hv))
  have hu' : u ^ (p ^ j) = 1 :=
    orderOf_dvd_iff_pow_eq_one.mp (hM ▸ Nat.dvd_lcm_left _ _)
  have hv' : v ^ (p ^ j) = 1 :=
    orderOf_dvd_iff_pow_eq_one.mp (hM ▸ Nat.dvd_lcm_right _ _)
  have hj0 : 0 < j := by
    by_contra! h
    simp only [show j = 0 by omega, pow_zero, pow_one] at hu' hv'
    simp [hu', hv', CharTwo.add_self_eq_zero] at hrel
  refine SignedPairSumBound.lift (Nat.one_lt_pow hj0.ne' hp.one_lt)
    (Nat.one_lt_pow hk.ne' hp.one_lt) (Odd.pow hodd) (Odd.pow hodd) (pow_dvd_pow p hj) ?_ ?_
  · rw [signedOrder_two_prime_pow_eq hp hodd hj0, signedOrder_two_prime_pow_eq hp hodd hk,
      Nat.sub_eq_zero_of_le (hj.trans hc), Nat.sub_eq_zero_of_le hc]
  · refine card_signedPowerResidues_add_eq_le (Nat.one_lt_pow hj0.ne' hp.one_lt)
      (Odd.pow hodd) hu' hv' ?_ ?_
    · intro r hur hvr
      rw [← hM]
      exact Nat.lcm_dvd (orderOf_dvd_of_pow_eq_one hur) (orderOf_dvd_of_pow_eq_one hvr)
    · rw [← hrel, ← add_assoc, CharTwo.add_self_eq_zero, zero_add]

/-- If the endpoint has too many representations of a nonzero residue,
the nullity is zero at every level of this prime tower. -/
theorem nullitySquare_prime_pow_eq_zero_of_pair_sum_violation {p : ℕ}
    (hp : p.Prime) (hodd : Odd p)
    (hfail : ¬SignedPairSumBound (p ^ padicValNat p (2 ^ orderOf (2 : ZMod p) - 1))
      (Odd.pow hodd)) (k : ℕ) :
    nullitySquare (p ^ k - 1) = 0 := by
  let c := padicValNat p (2 ^ orderOf (2 : ZMod p) - 1)
  have hc : 0 < c := one_le_padicValNat_two_pow_orderOf hp hodd
  have hzero (j : ℕ) (hj : j ≤ c) : nullitySquare (p ^ j - 1) = 0 := by
    apply nullitySquare_sub_one_eq_zero_of_no_five_term (Odd.pow hodd)
    intro u v _ _ hu hv hrel
    have lift (x : AlgebraicClosure (ZMod 2)) (hx : x ^ (p ^ j) = 1) : x ^ (p ^ c) = 1 :=
      orderOf_dvd_iff_pow_eq_one.mp ((orderOf_dvd_of_pow_eq_one hx).trans (pow_dvd_pow p hj))
    exact hfail (signedPairSumBound_of_five_term hp hodd hc le_rfl (lift u hu) (lift v hv) hrel)
  rcases le_total k c with h | h
  · exact hzero k h
  · exact (nullitySquare_prime_pow_eq_plateau hp hodd h).trans (hzero c le_rfl)

/-- Square-root signed-order bound (`pair_sums.tex`, Section 1; Blokhuis et al.
2018): if `p > 3` is prime and `d(p - 1) > 0`, then `ρ₂(p)² < p`. -/
theorem signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos {p : ℕ}
    (hp : p.Prime) (hp3 : 3 < p) (hpos : 0 < nullitySquare (p - 1)) :
    signedOrder 2 p (Nat.coprime_two_left.mpr (hp.odd_of_ne_two (by omega))) ^ 2 < p := by
  classical
  have : Fact p.Prime := ⟨hp⟩
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  let hcop := Nat.coprime_two_left.mpr hodd
  let ρ := signedOrder 2 p hcop
  let H := signedPowerResidues p hcop
  let Hval : Finset (ZMod p) := H.image Units.val
  have hHval_card : Hval.card = 2 * ρ := by
    rw [Finset.card_image_of_injective H Units.val_injective,
      card_signedPowerResidues hp.one_lt hodd hcop]
  have h0_not_mem : (0 : ZMod p) ∉ Hval := by
    intro h0
    obtain ⟨u, _, hu0⟩ := Finset.mem_image.mp h0
    exact Units.ne_zero u hu0
  rw [nullitySquare_eq_fibonacci_gcd_degree] at hpos
  obtain ⟨ζ, η, hζ1, _, hζp, hηp, hshift⟩ :=
    GridFibonacci.exists_root_pair_of_gcdDegree_pos (AlgebraicClosure (ZMod 2)) hodd hpos
  have hζord : orderOf ζ = p :=
    (hp.eq_one_or_self_of_dvd _ (orderOf_dvd_of_pow_eq_one hζp)).resolve_left
      (fun h => hζ1 (orderOf_eq_one_iff.mp h))
  have hexact : ∀ r : ℕ, ζ ^ r = 1 → η ^ r = 1 → p ∣ r := fun r hzr _ =>
    hζord ▸ orderOf_dvd_of_pow_eq_one hzr
  have hrel : (ζ + ζ⁻¹) + (η + η⁻¹) = 1 := by
    rw [← hshift, ← add_assoc, CharTwo.add_self_eq_zero, zero_add]
  have hfibers := card_signedPowerResidues_add_eq_le hp.one_lt hodd hζp hηp hexact hrel
  let F : ZMod p → Finset (ZMod p) := fun s => Hval.filter fun x => s - x ∈ Hval
  -- Sum of fiber sizes over all `s : ZMod p` equals `Hval.card ^ 2 = 4 * ρ ^ 2`.
  have hsum_eq : ∑ s : ZMod p, (F s).card = (Hval ×ˢ Hval).card := by
    symm
    calc
      (Hval ×ˢ Hval).card =
          ∑ s ∈ Finset.univ, ((Hval ×ˢ Hval).filter fun uv => uv.1 + uv.2 = s).card :=
        Finset.card_eq_sum_card_fiberwise (fun uv _ => Finset.mem_univ (uv.1 + uv.2))
      _ = ∑ s : ZMod p, (F s).card := by
        refine Finset.sum_congr rfl fun s _ => ?_
        refine Finset.card_bij (fun uv _ => uv.1) ?_ ?_ ?_
        · intro uv huv
          obtain ⟨hmem, hsum⟩ := Finset.mem_filter.mp huv
          obtain ⟨hu, hv⟩ := Finset.mem_product.mp hmem
          exact Finset.mem_filter.mpr ⟨hu, by rwa [← hsum, add_sub_cancel_left]⟩
        · intro u₁ hu₁ u₂ hu₂ hfst
          obtain ⟨_, hs₁⟩ := Finset.mem_filter.mp hu₁
          obtain ⟨_, hs₂⟩ := Finset.mem_filter.mp hu₂
          apply Prod.ext hfst
          have : u₁.1 + u₁.2 = u₂.1 + u₂.2 := hs₁.trans hs₂.symm
          rw [hfst] at this
          exact add_left_cancel this
        · intro x hx
          obtain ⟨hxH, hsxH⟩ := Finset.mem_filter.mp hx
          exact ⟨(x, s - x), Finset.mem_filter.mpr
            ⟨Finset.mem_product.mpr ⟨hxH, hsxH⟩, add_sub_cancel x s⟩, rfl⟩
  have hF0 : (F 0).card ≤ 2 * ρ :=
    (Finset.card_filter_le _ _).trans hHval_card.le
  let Rest : Finset (ZMod p) := (Finset.univ.erase 0) \ Hval
  have hdisj : Disjoint Hval Rest := Finset.disjoint_sdiff
  have hunion : Hval ∪ Rest = Finset.univ.erase 0 :=
    Finset.union_sdiff_of_subset fun x hx =>
      Finset.mem_erase.mpr ⟨fun h0 => h0_not_mem (h0 ▸ hx), Finset.mem_univ x⟩
  have hHval_le : 2 * ρ ≤ p - 1 := by
    have hsub : Hval ⊆ Finset.univ.erase 0 := by
      rw [← hunion]
      exact Finset.subset_union_left
    have := Finset.card_le_card hsub
    rw [hHval_card, Finset.card_erase_of_mem (Finset.mem_univ 0), Finset.card_univ,
      ZMod.card] at this
    exact this
  have hRest_card : Rest.card = p - 1 - 2 * ρ := by
    have h := Finset.card_union_of_disjoint hdisj
    rw [hunion, Finset.card_erase_of_mem (Finset.mem_univ 0), Finset.card_univ, ZMod.card,
      hHval_card] at h
    omega
  have hsum_split : ∑ s : ZMod p, (F s).card =
      (F 0).card + ∑ s ∈ Hval, (F s).card + ∑ s ∈ Rest, (F s).card := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : ZMod p)), ← hunion,
      Finset.sum_union hdisj, add_assoc]
  have hsum_H : ∑ s ∈ Hval, (F s).card ≤ 2 * ρ * 3 := by
    calc
      ∑ s ∈ Hval, (F s).card ≤ ∑ _s ∈ Hval, 3 :=
        Finset.sum_le_sum fun s hs =>
          hfibers.card_le_three s (fun h0 => h0_not_mem (h0 ▸ hs)) hs
      _ = 2 * ρ * 3 := by simp [hHval_card]
  have hsum_Rest : ∑ s ∈ Rest, (F s).card ≤ (p - 1 - 2 * ρ) * 4 := by
    calc
      ∑ s ∈ Rest, (F s).card ≤ ∑ _s ∈ Rest, 4 :=
        Finset.sum_le_sum fun s hs =>
          hfibers s (Finset.mem_erase.mp (Finset.mem_sdiff.mp hs).1).1
      _ = (p - 1 - 2 * ρ) * 4 := by simp [hRest_card]
  have hprod_card : (Hval ×ˢ Hval).card = 4 * ρ ^ 2 := by
    rw [Finset.card_product, hHval_card]
    ring
  have htotal : 4 * ρ ^ 2 ≤ 2 * ρ + 2 * ρ * 3 + (p - 1 - 2 * ρ) * 4 := by
    rw [← hprod_card, ← hsum_eq, hsum_split]
    exact Nat.add_le_add (Nat.add_le_add hF0 hsum_H) hsum_Rest
  have hle_p1 : ρ ^ 2 ≤ p - 1 := by omega
  change ρ ^ 2 < p
  omega

/-- Contrapositive of `signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos`:
any prime `p > 3` with `p ≤ ρ₂(p)²` satisfies `d(p - 1) = 0`. -/
theorem nullitySquare_prime_sub_one_eq_zero_of_le_signedOrder_sq {p : ℕ}
    (hp : p.Prime) (hp3 : 3 < p)
    (hle : p ≤ signedOrder 2 p (Nat.coprime_two_left.mpr (hp.odd_of_ne_two (by omega))) ^ 2) :
    nullitySquare (p - 1) = 0 := by
  by_contra hne
  exact absurd (signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos hp hp3
    (Nat.pos_of_ne_zero hne)) (by omega)

/-- Multiplicative-order corollary: if `p > 3` is prime and `d(p - 1) > 0`, then
`ord_p(2)² < 4 p`. Together with Erdős–Murty (1999), this shows prime mad numbers
have natural density zero in the primes. -/
theorem orderOf_two_sq_lt_four_mul_of_nullitySquare_prime_sub_one_pos {p : ℕ}
    (hp : p.Prime) (hp3 : 3 < p) (hpos : 0 < nullitySquare (p - 1)) :
    orderOf (2 : ZMod p) ^ 2 < 4 * p := by
  have hodd : Odd p := hp.odd_of_ne_two (by omega)
  let hcop := Nat.coprime_two_left.mpr hodd
  have hρ := signedOrder_sq_lt_of_nullitySquare_prime_sub_one_pos hp hp3 hpos
  have hdvd := (signedOrder_dvd_orderOf_and_dvd_two_mul 2 p hcop).2
  have hpos2 : 0 < 2 * signedOrder 2 p hcop :=
    mul_pos (by decide) (signedOrder_spec 2 p hcop).1
  have hle : orderOf (2 : ZMod p) ≤ 2 * signedOrder 2 p hcop := Nat.le_of_dvd hpos2 hdvd
  nlinarith

end SignedResiduePairSums

end LightsOutNumberTheory
