import LightsOut.ExternalResults.ButtonMadness
import Mathlib.Algebra.MvPolynomial.Nilpotent
import Mathlib.Algebra.MvPolynomial.NoZeroDivisors
import Mathlib.Algebra.MvPolynomial.PDeriv
import Mathlib.Dynamics.PeriodicPts.Lemmas
import Mathlib.FieldTheory.Finite.GaloisField
import Mathlib.FieldTheory.Perfect
import Mathlib.RingTheory.Polynomial.UniqueFactorization
import Mathlib.Tactic.ReduceModChar

/-! A geometrically irreducible component of the Wagstaff affine curve over `𝔽₂`.
A smooth `𝔽_(2^13)` point lies on one component. Its Frobenius orbit divides
`13` and has size at most the total degree `12`, so it descends to `𝔽₂`. -/

namespace LightsOutNumberTheory

private abbrev K := AlgebraicClosure (ZMod 2)

section SmoothPoint

open Polynomial

private theorem fixed_thirteen (x : K)
    (h : 1 + x ^ 4 + x ^ 5 + x ^ 6 + x ^ 11 + x ^ 12 + x ^ 13 = 0) :
    x ^ (2 ^ (13 : ℕ)) = x := by
  have : CharP K 2 := inferInstance
  have h4 : x ^ (2 ^ (4 : ℕ)) = 1 + x ^ 2 + x ^ 3 + x ^ 4 + x ^ 5 + x ^ 9 + x ^ 11 + x ^ 12 := by
    change x ^ (16 : ℕ) = _
    linear_combination (norm := (ring_nf; reduce_mod_char!)) (1 + x ^ 2 + x ^ 3) * h
  have h5 : x ^ (2 ^ (5 : ℕ)) = 1 + x ^ 5 + x ^ 7 + x ^ 9 + x ^ 10 := by
    rw [pow_succ (2 : ℕ) 4, pow_mul, h4]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (x ^ 4 + x ^ 5 + x ^ 6 + x ^ 7 + x ^ 9 + x ^ 10 + x ^ 11) * h
  have h6 : x ^ (2 ^ (6 : ℕ)) = x + x ^ 2 + x ^ 3 + x ^ 4 + x ^ 5 + x ^ 10 := by
    rw [pow_succ (2 : ℕ) 5, pow_mul, h5]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (1 + x + x ^ 2 + x ^ 3 + x ^ 5 + x ^ 6 + x ^ 7) * h
  have h7 : x ^ (2 ^ (7 : ℕ)) =
      x + x ^ 2 + x ^ 3 + x ^ 5 + x ^ 6 + x ^ 7 + x ^ 8 + x ^ 10 + x ^ 12 := by
    rw [pow_succ (2 : ℕ) 6, pow_mul, h6]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (x + x ^ 3 + x ^ 4 + x ^ 6 + x ^ 7) * h
  have h8 : x ^ (2 ^ (8 : ℕ)) =
      1 + x ^ 2 + x ^ 3 + x ^ 4 + x ^ 6 + x ^ 7 + x ^ 8 + x ^ 9 + x ^ 10 := by
    rw [pow_succ (2 : ℕ) 7, pow_mul, h7]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (1 + x ^ 3 + x ^ 4 + x ^ 5 + x ^ 6 + x ^ 8 + x ^ 10 + x ^ 11) * h
  have h9 : x ^ (2 ^ (9 : ℕ)) = 1 + x + x ^ 4 + x ^ 6 + x ^ 8 + x ^ 9 + x ^ 11 := by
    rw [pow_succ (2 : ℕ) 8, pow_mul, h8]
    linear_combination (norm := (ring_nf; reduce_mod_char!)) (x + x ^ 5 + x ^ 6 + x ^ 7) * h
  have h10 : x ^ (2 ^ (10 : ℕ)) = 1 + x ^ 2 + x ^ 4 + x ^ 6 + x ^ 8 + x ^ 11 + x ^ 12 := by
    rw [pow_succ (2 : ℕ) 9, pow_mul, h9]
    linear_combination (norm := (ring_nf; reduce_mod_char!)) (x ^ 4 + x ^ 6 + x ^ 8 + x ^ 9) * h
  have h11 : x ^ (2 ^ (11 : ℕ)) = x + x ^ 3 + x ^ 6 + x ^ 7 + x ^ 12 := by
    rw [pow_succ (2 : ℕ) 10, pow_mul, h10]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (1 + x + x ^ 3 + x ^ 6 + x ^ 7 + x ^ 9 + x ^ 10 + x ^ 11) * h
  have h12 : x ^ (2 ^ (12 : ℕ)) = x + x ^ 3 + x ^ 6 + x ^ 8 + x ^ 11 := by
    rw [pow_succ (2 : ℕ) 11, pow_mul, h11]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (x + x ^ 2 + x ^ 3 + x ^ 5 + x ^ 7 + x ^ 8 + x ^ 10 + x ^ 11) * h
  rw [pow_succ (2 : ℕ) 12, pow_mul, h12]
  linear_combination (norm := (ring_nf; reduce_mod_char!))
    (x + x ^ 2 + x ^ 5 + x ^ 6 + x ^ 8 + x ^ 9) * h

private theorem wagstaffAffinePoint_thirteen_smooth :
    ∃ P : WagstaffAffinePoint 13,
      (MvPolynomial.pderiv 0 wagstaffAffinePolynomial).eval₂ (ZMod.castHom (dvd_refl 2) K)
        (fun i => if i = 0 then P.val.1 else P.val.2) ≠ 0 := by
  have : CharP K 2 := inferInstance
  let F : K[X] := 1 + X ^ 4 + X ^ 5 + X ^ 6 + X ^ 11 + X ^ 12 + X ^ 13
  have hdeg : F.degree = 13 := by
    dsimp [F]
    compute_degree <;> simp
  obtain ⟨x, hx⟩ := IsAlgClosed.exists_root F (by rw [hdeg]; decide)
  have h : 1 + x ^ 4 + x ^ 5 + x ^ 6 + x ^ 11 + x ^ 12 + x ^ 13 = 0 := by
    simpa [F, IsRoot.def] using hx
  have hx0 : x ≠ 0 := by rintro rfl; simp at h
  have hx1 : x ≠ 1 := by
    rintro rfl
    norm_num at h
    reduce_mod_char! at h
    exact one_ne_zero h
  let y := x ^ 5 + x ^ 3
  have hxq := fixed_thirteen x h
  have hyq : y ^ (2 ^ (13 : ℕ)) = y := by
    change (x ^ 5 + x ^ 3) ^ (2 ^ (13 : ℕ)) = _
    rw [add_pow_char_pow, pow_right_comm x 5, pow_right_comm x 3, hxq]
  let A := x ^ 2 + x + 1
  let B := y ^ 2 + y + 1
  have hEq : A ^ 3 * B ^ 3 + (A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3 = 0 := by
    dsimp [A, B, y]
    linear_combination (norm := (ring_nf; reduce_mod_char!))
      (1 + x + x ^ 2 + x ^ 4 + x ^ 5 + x ^ 6 + x ^ 7 + x ^ 11 + x ^ 13 +
        x ^ 14 + x ^ 17 + x ^ 18 + x ^ 19 + x ^ 20 + x ^ 23) * h
  let f : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K
  let v : Fin 2 → K := fun i => if i = 0 then x else y
  let e : MvPolynomial (Fin 2) (ZMod 2) →+* K := MvPolynomial.eval₂Hom f v
  have heA : e (MvPolynomial.X 0 ^ 2 + MvPolynomial.X 0 + 1) = A := by simp [e, v, A]
  have heB : e (MvPolynomial.X 1 ^ 2 + MvPolynomial.X 1 + 1) = B := by simp [e, v, B]
  have hE : e wagstaffAffinePolynomial = 0 := by
    change e ((MvPolynomial.X 0 ^ 2 + MvPolynomial.X 0 + 1) ^ 3 *
      (MvPolynomial.X 1 ^ 2 + MvPolynomial.X 1 + 1) ^ 3 +
      ((MvPolynomial.X 0 ^ 2 + MvPolynomial.X 0 + 1) ^ 2 + 1) *
        (MvPolynomial.X 1 ^ 2 + MvPolynomial.X 1 + 1) ^ 3 +
      ((MvPolynomial.X 1 ^ 2 + MvPolynomial.X 1 + 1) ^ 2 + 1) *
        (MvPolynomial.X 0 ^ 2 + MvPolynomial.X 0 + 1) ^ 3) = 0
    simp only [map_add, map_mul, map_one, map_pow, heA, heB]
    exact hEq
  refine ⟨⟨(x, y), hxq, hyq, hE⟩, ?_⟩
  change e (MvPolynomial.pderiv 0 wagstaffAffinePolynomial) ≠ 0
  have hnonzero (z : K) (hz : z ^ (2 ^ (13 : ℕ)) = z) : z ^ 2 + z + 1 ≠ 0 := by
    intro he
    have hz0 : z ≠ 0 := by rintro rfl; simp at he
    have hn : z ^ 3 = 1 := by
      linear_combination (norm := (ring_nf; reduce_mod_char!)) (z + 1) * he
    have hn' : z ^ 8191 = 1 := by
      apply mul_right_cancel₀ hz0
      rw [← pow_succ, one_mul]
      exact hz
    have hdiv : orderOf z ∣ 1 := by
      exact (by decide : (Nat.gcd 3 8191) = 1) ▸
        Nat.dvd_gcd (orderOf_dvd_of_pow_eq_one hn) (orderOf_dvd_of_pow_eq_one hn')
    have hz1 := orderOf_eq_one_iff.mp (Nat.dvd_one.mp hdiv)
    rw [hz1] at he
    norm_num at he
    reduce_mod_char! at he
    exact one_ne_zero he
  have hA0 : A ≠ 0 := hnonzero x hxq
  have hB0 : B ≠ 0 := hnonzero y hyq
  have hA1 : A ≠ 1 := by
    intro hA
    have hsum : x ^ 2 + x = 0 := by
      dsimp [A] at hA
      apply add_right_cancel (b := (1 : K))
      rwa [zero_add]
    have hmul : x * (x + 1) = 0 := by rwa [mul_add, ← pow_two, mul_one]
    exact hx1 (CharTwo.add_eq_zero.mp ((mul_eq_zero.mp hmul).resolve_left hx0))
  let U : MvPolynomial (Fin 2) (ZMod 2) := MvPolynomial.X 0 ^ 2 + MvPolynomial.X 0 + 1
  let V : MvPolynomial (Fin 2) (ZMod 2) := MvPolynomial.X 1 ^ 2 + MvPolynomial.X 1 + 1
  have : CharP (MvPolynomial (Fin 2) (ZMod 2)) 2 :=
    charP_of_injective_ringHom (MvPolynomial.C_injective (Fin 2) (ZMod 2)) 2
  have hU : MvPolynomial.pderiv 0 U = 1 := by
    simp [U, nsmul_eq_mul, CharTwo.two_eq_zero]
  have hV : MvPolynomial.pderiv 0 V = 0 := by
    simp [V, MvPolynomial.pderiv_X_of_ne (by decide : (1 : Fin 2) ≠ 0)]
  have hderiv : MvPolynomial.pderiv 0 wagstaffAffinePolynomial =
      U ^ 2 * (V ^ 3 + V ^ 2 + 1) := by
    change MvPolynomial.pderiv 0 (U ^ 3 * V ^ 3 + (U ^ 2 + 1) * V ^ 3 +
      (V ^ 2 + 1) * U ^ 3) = _
    simp [hU, hV, nsmul_eq_mul]
    ring_nf
    reduce_mod_char!
  rw [hderiv]
  change e U = A at heA
  change e V = B at heB
  simp only [map_mul, map_one, map_add, map_pow, heA, heB]
  intro he
  have he' : B ^ 3 + B ^ 2 + 1 = 0 := (mul_eq_zero.mp he).resolve_left (pow_ne_zero _ hA0)
  have hEq' : (A ^ 2 + 1) * B ^ 3 = 0 := by
    linear_combination (norm := ring_nf) hEq - A ^ 3 * he'
  exact hA1 (CharTwo.sq_injective (by simpa only [one_pow] using
    (CharTwo.add_eq_zero.mp ((mul_eq_zero.mp hEq').resolve_right (pow_ne_zero _ hB0)))))

end SmoothPoint

open MvPolynomial

private abbrev Poly := MvPolynomial (Fin 2) K

private theorem exists_irreducible_vanishing (F : Poly) (hF : F ≠ 0)
    (e : Poly →+* K) (he : e F = 0) : ∃ G : Poly, Irreducible G ∧ G ∣ F ∧ e G = 0 := by
  induction F using WfDvdMonoid.induction_on_irreducible with
  | zero => exact (hF rfl).elim
  | unit u hu => exact ((hu.map e).ne_zero he).elim
  | mul a i ha hi ih =>
    rw [map_mul, mul_eq_zero] at he
    rcases he with hi0 | ha0
    · exact ⟨i, hi, dvd_mul_right _ _, hi0⟩
    · obtain ⟨G, hG, hd, hG0⟩ := ih ha ha0
      exact ⟨G, hG, hd.trans (dvd_mul_left _ _), hG0⟩

private theorem eq_of_associated_of_coeff_one {G H : Poly} {m : Fin 2 →₀ ℕ}
    (hG : G.coeff m = 1) (hH : H.coeff m = 1) (ha : Associated G H) : G = H := by
  obtain ⟨u, hu⟩ := ha
  obtain ⟨c, _, hc⟩ := isUnit_iff_eq_C_of_isReduced.mp u.isUnit
  rw [hc, mul_comm] at hu
  have he := congrArg (fun P : Poly => P.coeff m) hu
  simp only [coeff_C_mul, hG, hH, mul_one] at he
  simpa [he] using hu

private theorem isRelPrime_of_irreducible {G H : Poly} (hG : Irreducible G)
    (hH : Irreducible H) (hne : ¬ Associated G H) : IsRelPrime G H := by
  intro D hdG hdH
  by_contra hu
  have hDG : Associated G D := Classical.not_not.mp
    (fun h => hu ((hG.isUnit_iff_not_associated_of_dvd hdG).mpr h))
  have hDH : Associated H D := Classical.not_not.mp
    (fun h => hu ((hH.isUnit_iff_not_associated_of_dvd hdH).mpr h))
  exact hne (hDG.trans hDH.symm)

private theorem unique_normalized_factor_at_smooth_point {F G H : Poly} {m : Fin 2 →₀ ℕ}
    (e : Poly →+* K) (i : Fin 2) (hsmooth : e (pderiv i F) ≠ 0)
    (hGi : Irreducible G) (hHi : Irreducible H) (hGF : G ∣ F) (hHF : H ∣ F)
    (hG0 : e G = 0) (hH0 : e H = 0) (hG1 : G.coeff m = 1) (hH1 : H.coeff m = 1) :
    G = H := by
  by_contra hne
  have hrel := isRelPrime_of_irreducible hGi hHi
    (fun h => hne (eq_of_associated_of_coeff_one hG1 hH1 h))
  obtain ⟨Q, hQ⟩ := hrel.mul_dvd hGF hHF
  apply hsmooth
  rw [hQ]
  simp only [pderiv_mul, map_add, map_mul, hG0, hH0, zero_mul, mul_zero, add_zero]

private noncomputable def polyFrob (j : ℕ) : Poly ≃+* Poly :=
  MvPolynomial.mapEquiv _ (iterateFrobeniusEquiv K 2 j)

private theorem polyFrob_coeff (j : ℕ) (G : Poly) (m : Fin 2 →₀ ℕ) :
    (polyFrob j G).coeff m = G.coeff m ^ (2 ^ j) := by
  rw [polyFrob, mapEquiv_apply, coeff_map]
  rfl

private theorem polyFrob_iterate (j : ℕ) (G : Poly) : (polyFrob 1)^[j] G = polyFrob j G := by
  induction j with
  | zero =>
    ext m
    simp [polyFrob_coeff]
  | succ j ih =>
    rw [Function.iterate_succ_apply', ih]
    ext m
    simp only [polyFrob_coeff, pow_one]
    rw [← pow_mul, ← pow_succ]

private noncomputable abbrev f₂ : ZMod 2 →+* K := ZMod.castHom (dvd_refl 2) K

private theorem polyFrob_map_f₂ (j : ℕ) (F : MvPolynomial (Fin 2) (ZMod 2)) :
    polyFrob j (MvPolynomial.map f₂ F) = MvPolynomial.map f₂ F := by
  ext m
  rw [polyFrob_coeff, coeff_map]
  have h : ∀ x : ZMod 2, x = 0 ∨ x = 1 := by decide
  rcases h (F.coeff m) with h0 | h1
  · simp [h0]
  · simp [h1]

private theorem eval_polyFrob_at_fixed {j : ℕ} (v : Fin 2 → K)
    (hv : ∀ i, v i ^ (2 ^ j) = v i) (G : Poly) :
    MvPolynomial.eval v (polyFrob j G) = (MvPolynomial.eval v G) ^ (2 ^ j) := by
  change eval v (MvPolynomial.map ((iterateFrobeniusEquiv K 2 j).toRingHom) G) =
    (eval v G) ^ (2 ^ j)
  let e := (iterateFrobeniusEquiv K 2 j).toRingHom
  have he : e ∘ v = v := funext hv
  change eval v (MvPolynomial.map e G) = e (eval v G)
  rw [eval_map]
  have heval := eval₂_comp_left e (RingHom.id K) v G
  rw [he, RingHom.comp_id, eval₂_id] at heval
  exact heval.symm

private theorem totalDegree_prod {ι : Type*} (s : Finset ι) (G : ι → Poly)
    (hG : ∀ i ∈ s, G i ≠ 0) : (∏ i ∈ s, G i).totalDegree = ∑ i ∈ s, (G i).totalDegree := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert i s hi ih =>
    have hs : ∀ j ∈ s, G j ≠ 0 := fun j hj => hG j (Finset.mem_insert_of_mem hj)
    rw [Finset.prod_insert hi, Finset.sum_insert hi,
      totalDegree_mul_of_isDomain (hG i (Finset.mem_insert_self _ _))
        (Finset.prod_ne_zero_iff.mpr hs), ih hs]

private theorem polyFrob_fixed_of_period {F G : Poly} {m : Fin 2 →₀ ℕ}
    (hF : F ≠ 0) (hFd : F.totalDegree ≤ 12) (hFF : ∀ j, polyFrob j F = F)
    (hG : Irreducible G) (hd : G ∣ F) (hG1 : G.coeff m = 1)
    (hperiod : polyFrob 13 G = G) : polyFrob 1 G = G := by
  classical
  let f : Poly → Poly := polyFrob 1
  have hper : Function.IsPeriodicPt f 13 G := (polyFrob_iterate 13 G).trans hperiod
  by_contra hne
  have : Fact (Nat.Prime 13) := ⟨by decide⟩
  have hmin : Function.minimalPeriod f G = 13 := Function.minimalPeriod_eq_prime hper hne
  let H (i : Fin 13) := polyFrob i.val G
  have hHirr (i : Fin 13) : Irreducible (H i) := hG.map (polyFrob i.val).toMulEquiv
  have hHd (i : Fin 13) : H i ∣ F := hFF i.val ▸ map_dvd (polyFrob i.val) hd
  have hH1 (i : Fin 13) : (H i).coeff m = 1 := by simp [H, polyFrob_coeff, hG1]
  have hinj : Function.Injective H := by
    intro i j he
    apply Fin.ext
    have hi : i.val < Function.minimalPeriod f G := by rw [hmin]; exact i.isLt
    have hj : j.val < Function.minimalPeriod f G := by rw [hmin]; exact j.isLt
    exact Function.iterate_injOn_Iio_minimalPeriod hi hj (by
      simpa only [f, polyFrob_iterate] using he)
  have hcop : Pairwise (fun i j => IsRelPrime (H i) (H j)) :=
    fun i j hne => isRelPrime_of_irreducible (hHirr i) (hHirr j)
      (fun he => hne (hinj (eq_of_associated_of_coeff_one (hH1 i) (hH1 j) he)))
  have hdvd := Fintype.prod_dvd_of_isRelPrime hcop hHd
  have hdeg := totalDegree_le_of_dvd_of_isDomain hdvd hF
  rw [totalDegree_prod Finset.univ H (fun i _ => (hHirr i).ne_zero)] at hdeg
  have hone (i : Fin 13) : 1 ≤ (H i).totalDegree := by
    by_contra! h
    have hd0 : (H i).totalDegree = 0 := by omega
    have he := totalDegree_eq_zero_iff_eq_C.mp hd0
    have hc : (H i).coeff 0 ≠ 0 := by
      intro hz
      exact (hHirr i).ne_zero (by simpa [hz] using he)
    exact (hHirr i).not_isUnit (isUnit_iff_totalDegree_of_isReduced.mpr
      ⟨isUnit_iff_ne_zero.mpr hc, hd0⟩)
  have hb : 13 ≤ ∑ i : Fin 13, (H i).totalDegree := by
    simpa using (Finset.sum_le_sum (fun i (_ : i ∈ (Finset.univ : Finset (Fin 13))) => hone i))
  omega

private theorem poly_descend {G : Poly} (hG : polyFrob 1 G = G) :
    ∃ B : MvPolynomial (Fin 2) (ZMod 2), MvPolynomial.map f₂ B = G := by
  classical
  let c (m : Fin 2 →₀ ℕ) : ZMod 2 := if G.coeff m = 0 then 0 else 1
  refine ⟨G.support.sum (fun m => MvPolynomial.monomial m (c m)), ?_⟩
  rw [map_sum]
  calc
    _ = ∑ m ∈ G.support, MvPolynomial.monomial m (G.coeff m) := by
      apply Finset.sum_congr rfl
      intro m hm
      have h0 := mem_support_iff.mp hm
      have hc : G.coeff m ^ 2 = G.coeff m := by
        simpa only [polyFrob_coeff, pow_one] using congrArg (fun P : Poly => P.coeff m) hG
      have hmul : G.coeff m * (G.coeff m - 1) = 0 := by
        rw [mul_sub, ← pow_two, hc, mul_one, sub_self]
      have h1 := sub_eq_zero.mp ((mul_eq_zero.mp hmul).resolve_left h0)
      simp [c, h1]
    _ = G := (as_sum G).symm

set_option maxHeartbeats 450000 in
-- Elaborate the evaluation maps and the two descents into the algebraic closure.
/-- The Wagstaff affine polynomial has a factor over `𝔽₂` that is irreducible over
the algebraic closure, of degree at most twelve. -/
theorem wagstaff_exists_geometricallyIrreducible_factor :
    ∃ B : MvPolynomial (Fin 2) (ZMod 2), B ∣ wagstaffAffinePolynomial ∧
      Irreducible (MvPolynomial.map f₂ B) ∧ B.totalDegree ≤ 12 := by
  obtain ⟨P, hs⟩ := wagstaffAffinePoint_thirteen_smooth
  let v : Fin 2 → K := fun i => if i = 0 then P.val.1 else P.val.2
  let F : Poly := MvPolynomial.map f₂ wagstaffAffinePolynomial
  have hv : ∀ i, v i ^ (2 ^ 13) = v i := by
    intro i
    dsimp [v]
    split
    · exact P.property.1
    · exact P.property.2.1
  have hF0 : MvPolynomial.eval v F = 0 := by
    rw [show MvPolynomial.eval v F = MvPolynomial.eval₂ f₂ v wagstaffAffinePolynomial
      from eval_map _ _ _]
    exact P.property.2.2
  have hsF : MvPolynomial.eval v (pderiv 0 F) ≠ 0 := by
    simpa only [F, pderiv_map, eval_map] using hs
  have hF : F ≠ 0 := by
    intro h
    exact hsF (by simp [h])
  have hFD : F.totalDegree ≤ 12 := by
    exact (Finset.sup_mono (support_map_subset _ _)).trans
      wagstaffAffinePolynomial_totalDegree_le
  obtain ⟨A, hAi, hAd, hA0⟩ := exists_irreducible_vanishing F hF (MvPolynomial.eval v) hF0
  obtain ⟨m, hm⟩ := support_nonempty.mpr hAi.ne_zero
  have hm0 : A.coeff m ≠ 0 := mem_support_iff.mp hm
  let G := MvPolynomial.C (A.coeff m)⁻¹ * A
  have hu : IsUnit (MvPolynomial.C (A.coeff m)⁻¹ : Poly) :=
    (isUnit_iff_ne_zero.mpr (inv_ne_zero hm0)).map MvPolynomial.C
  have hassoc : Associated G A := (associated_isUnit_mul_left_iff hu).mpr (Associated.refl A)
  have hGi : Irreducible G := hassoc.symm.irreducible hAi
  have hGd : G ∣ F := hassoc.dvd.trans hAd
  have hG1 : G.coeff m = 1 := by simp [G, coeff_C_mul, hm0]
  have hG0 : MvPolynomial.eval v G = 0 := by simp [G, hA0]
  have hp : polyFrob 13 G = G := by
    have h₁ : Irreducible (polyFrob 13 G) := hGi.map (polyFrob 13).toMulEquiv
    have h₂ : polyFrob 13 G ∣ F := by
      have he : polyFrob 13 F = F := polyFrob_map_f₂ 13 _
      rw [← he]
      exact map_dvd (polyFrob 13) hGd
    have h₃ : MvPolynomial.eval v (polyFrob 13 G) = 0 := by
      rw [eval_polyFrob_at_fixed v hv, hG0]
      simp
    have h₄ : (polyFrob 13 G).coeff m = 1 := by simp [polyFrob_coeff, hG1]
    exact unique_normalized_factor_at_smooth_point (MvPolynomial.eval v) 0 hsF
      h₁ hGi h₂ hGd h₃ hG0 h₄ hG1
  have hfix := polyFrob_fixed_of_period hF hFD (fun j => polyFrob_map_f₂ j _)
    hGi hGd hG1 hp
  obtain ⟨B, hB⟩ := poly_descend hfix
  refine ⟨B, ?_, hB ▸ hGi, ?_⟩
  · -- Descend the cofactor as well, using cancellation by the nonzero factor.
    obtain ⟨C, hC⟩ := hGd
    have hCfix : polyFrob 1 C = C := by
      have he : polyFrob 1 F = F := polyFrob_map_f₂ 1 _
      have hh := congrArg (polyFrob 1) hC
      rw [he, map_mul, hfix] at hh
      exact mul_left_cancel₀ hGi.ne_zero (hh.symm.trans hC)
    obtain ⟨D, hD⟩ := poly_descend hCfix
    refine ⟨D, MvPolynomial.map_injective _ f₂.injective ?_⟩
    rw [map_mul, hB, hD]
    exact hC
  · have hn := totalDegree_le_of_dvd_of_isDomain hGd hF
    have he : (MvPolynomial.map f₂ B).totalDegree = B.totalDegree := by
      unfold MvPolynomial.totalDegree
      rw [support_map_of_injective B f₂.injective]
    rw [hB] at he
    exact he ▸ hn.trans hFD

private theorem binaryAffinePoint_finite (F : MvPolynomial (Fin 2) (ZMod 2)) {r : ℕ}
    (hr : 0 < r) : Finite (BinaryAffinePoint F r) := by
  classical
  let R : Polynomial K := Polynomial.X ^ (2 ^ r) - Polynomial.X
  have hq : 1 < (2 : ℕ) ^ r := Nat.one_lt_pow hr.ne' (by decide)
  have hR : R ≠ 0 := by
    change (Polynomial.X : Polynomial K) ^ (2 ^ r) - Polynomial.X ≠ 0
    intro he
    have h := congrArg Polynomial.natDegree (sub_eq_zero.mp he)
    simp at h
    omega
  let T := R.roots.toFinset
  have hmem {z : K} (hz : z ^ (2 ^ r) = z) : z ∈ T := by
    rw [Multiset.mem_toFinset, Polynomial.mem_roots hR, Polynomial.IsRoot.def]
    simpa [R] using sub_eq_zero.mpr hz
  let f (z : BinaryAffinePoint F r) : T × T :=
    (⟨z.val.1, hmem z.property.1⟩, ⟨z.val.2, hmem z.property.2.1⟩)
  apply Finite.of_injective f
  intro a b he
  exact Subtype.ext (congrArg (fun z : T × T => ((z.1 : K), (z.2 : K))) he)

private theorem card_binaryAffinePoint_le_of_dvd {B F : MvPolynomial (Fin 2) (ZMod 2)}
    (hd : B ∣ F) {r : ℕ} (hr : 0 < r) :
    Nat.card (BinaryAffinePoint B r) ≤ Nat.card (BinaryAffinePoint F r) := by
  have := binaryAffinePoint_finite F hr
  obtain ⟨C, rfl⟩ := hd
  let f (P : BinaryAffinePoint B r) : BinaryAffinePoint (B * C) r :=
    ⟨P.val, P.property.1, P.property.2.1, by rw [eval₂_mul, P.property.2.2, zero_mul]⟩
  apply Nat.card_le_card_of_injective f
  intro P Q he
  exact Subtype.ext (congrArg (fun t : BinaryAffinePoint (B * C) r => t.val) he)

/-- The general affine plane-curve estimate suffices to discharge the Wagstaff
point-count hypothesis. The estimate itself is the affine corollary of
Aubry–Perret, *A Weil theorem for singular curves*, Corollary 2.5:
subtract at most `d` projective points at infinity from the degree-`d` bound.
The square-root error is rounded up to `2^((r+1)/2)`. -/
theorem wagstaffAffinePointCountBound_of_affine_plane_estimate
    (hplane : ∀ F : MvPolynomial (Fin 2) (ZMod 2), Irreducible (MvPolynomial.map f₂ F) →
      ∀ r : ℕ, 0 < r → Odd r →
        2 ^ r + 1 ≤ Nat.card (BinaryAffinePoint F r) +
          (F.totalDegree - 1) * (F.totalDegree - 2) * 2 ^ ((r + 1) / 2) + F.totalDegree) :
    WagstaffAffinePointCountBound := by
  obtain ⟨F, hd, hi, hdeg⟩ := wagstaff_exists_geometricallyIrreducible_factor
  intro r hr ho
  have hr0 : 0 < r := by omega
  have hcard := card_binaryAffinePoint_le_of_dvd hd hr0
  have herror : (F.totalDegree - 1) * (F.totalDegree - 2) ≤ 110 :=
    Nat.mul_le_mul (by omega : F.totalDegree - 1 ≤ 11) (by omega : F.totalDegree - 2 ≤ 10)
  exact (hplane F hi r hr0 ho).trans
    (Nat.add_le_add (Nat.add_le_add hcard (Nat.mul_le_mul_right _ herror)) hdeg)

/-- For any finite field `F` over `𝔽₂` in which `fF = B.map (algebraMap (ZMod 2) F)`
and `gF = G₀.map (algebraMap (ZMod 2) F)` have a point `fF(x) = 0, gF(x) ≠ 0`,
lifting along `F →ₐ[ZMod 2] 𝔽̄₂` produces a nondegenerate `WagstaffAffinePoint r`
when `#F = 2^r`. Keeping `F` abstract avoids unfolding `GaloisField` during
`AlgebraicClosure` synthesis. -/
private theorem wagstaff_point_of_finite_field_step
    {B G₀ : MvPolynomial (Fin 2) (ZMod 2)}
    (hBdvd : B ∣ wagstaffAffinePolynomial)
    (hBirr : Irreducible (MvPolynomial.map f₂ B))
    (hBdeg : B.totalDegree ≤ 12)
    (hG₀ : G₀ = MvPolynomial.X 0 * (MvPolynomial.X 0 + 1) *
      (MvPolynomial.X 1 * (MvPolynomial.X 1 + 1)))
    (hG₀_deg : G₀.totalDegree ≤ 4)
    (hndvd_K : ¬ MvPolynomial.map f₂ B ∣ MvPolynomial.map f₂ G₀)
    {N r : ℕ}
    (hN : ∀ (F : Type) [Field F] [Fintype F], N < Fintype.card F →
      ∀ f g : MvPolynomial (Fin 2) F, f.totalDegree ≤ 12 → g.totalDegree ≤ 4 →
        Irreducible (f.map (algebraMap F (AlgebraicClosure F))) → ¬ f ∣ g →
          ∃ x : Fin 2 → F, MvPolynomial.eval x f = 0 ∧ MvPolynomial.eval x g ≠ 0)
    (F : Type) [Field F] [Fintype F] [Algebra (ZMod 2) F]
    (hcardF : Fintype.card F = 2 ^ r) (hNlt : N < Fintype.card F) (ho : Odd r) :
    WagstaffCurveHasNontrivialPoint r := by
  let fF : MvPolynomial (Fin 2) F := MvPolynomial.map (algebraMap (ZMod 2) F) B
  let gF : MvPolynomial (Fin 2) F := MvPolynomial.map (algebraMap (ZMod 2) F) G₀
  have hfF_deg : fF.totalDegree ≤ 12 :=
    (Finset.sup_mono (MvPolynomial.support_map_subset _ _)).trans hBdeg
  have hgF_deg : gF.totalDegree ≤ 4 :=
    (Finset.sup_mono (MvPolynomial.support_map_subset _ _)).trans hG₀_deg
  have : Algebra.IsAlgebraic (ZMod 2) F := Algebra.IsAlgebraic.of_finite (ZMod 2) F
  let e : AlgebraicClosure F ≃ₐ[ZMod 2] K :=
    IsAlgClosure.equivOfAlgebraic (ZMod 2) F (AlgebraicClosure F) K
  let E : MvPolynomial (Fin 2) (AlgebraicClosure F) ≃+* MvPolynomial (Fin 2) K :=
    MvPolynomial.mapEquiv (Fin 2) e.toRingEquiv
  have hE (P : MvPolynomial (Fin 2) (ZMod 2)) :
      E ((P.map (algebraMap (ZMod 2) F)).map (algebraMap F (AlgebraicClosure F))) =
        P.map f₂ := by
    change MvPolynomial.map e.toRingHom
      (MvPolynomial.map (algebraMap F (AlgebraicClosure F))
        (MvPolynomial.map (algebraMap (ZMod 2) F) P)) = MvPolynomial.map f₂ P
    rw [MvPolynomial.map_map, MvPolynomial.map_map]
    exact congrArg (fun g => MvPolynomial.map g P) (RingHom.ext_zmod _ f₂)
  have hEf : E (fF.map (algebraMap F (AlgebraicClosure F))) = MvPolynomial.map f₂ B := hE B
  have hEg : E (gF.map (algebraMap F (AlgebraicClosure F))) = MvPolynomial.map f₂ G₀ := hE G₀
  have hfF_irr : Irreducible (fF.map (algebraMap F (AlgebraicClosure F))) := by
    rw [← E.symm_apply_apply (fF.map (algebraMap F (AlgebraicClosure F))), hEf]
    exact hBirr.map E.symm.toMulEquiv
  have hfg_ndvd : ¬ fF ∣ gF := by
    intro hd
    apply hndvd_K
    have hd1 : fF.map (algebraMap F (AlgebraicClosure F)) ∣
        gF.map (algebraMap F (AlgebraicClosure F)) :=
      map_dvd (MvPolynomial.map (algebraMap F (AlgebraicClosure F))) hd
    have hd2 : E (fF.map (algebraMap F (AlgebraicClosure F))) ∣
        E (gF.map (algebraMap F (AlgebraicClosure F))) :=
      map_dvd E.toRingHom hd1
    rwa [hEf, hEg] at hd2
  obtain ⟨x, hxf, hxg⟩ := hN F hNlt fF gF hfF_deg hgF_deg hfF_irr hfg_ndvd
  let ι : F →ₐ[ZMod 2] K := IsAlgClosed.lift
  let u : K := ι (x 0)
  let v : K := ι (x 1)
  have hu : u ^ (2 ^ r) = u := by
    dsimp only [u]
    rw [← map_pow, ← hcardF, FiniteField.pow_card]
  have hv : v ^ (2 ^ r) = v := by
    dsimp only [v]
    rw [← map_pow, ← hcardF, FiniteField.pow_card]
  let pt : Fin 2 → K := fun i => if i = 0 then u else v
  have hpt_eq : pt = ⇑ι.toRingHom ∘ x := by
    funext i
    fin_cases i <;> rfl
  have hι_hom : ι.toRingHom.comp (algebraMap (ZMod 2) F) = f₂ := RingHom.ext_zmod _ _
  have heval (P : MvPolynomial (Fin 2) (ZMod 2)) :
      MvPolynomial.eval₂ f₂ pt P =
        ι (MvPolynomial.eval x (P.map (algebraMap (ZMod 2) F))) := by
    rw [hpt_eq, ← hι_hom, MvPolynomial.eval_map]
    exact (MvPolynomial.eval₂_comp_left ι.toRingHom (algebraMap (ZMod 2) F) x P).symm
  have hB_pt : MvPolynomial.eval₂ f₂ pt B = 0 := by
    rw [heval]
    change ι (MvPolynomial.eval x fF) = 0
    rw [hxf, map_zero]
  have hW_pt : MvPolynomial.eval₂ f₂ pt wagstaffAffinePolynomial = 0 := by
    obtain ⟨C, hC⟩ := hBdvd
    rw [hC, MvPolynomial.eval₂_mul, hB_pt, zero_mul]
  have hG_pt : MvPolynomial.eval₂ f₂ pt G₀ ≠ 0 := by
    rw [heval]
    change ι (MvPolynomial.eval x gF) ≠ 0
    exact fun h0 => hxg (ι.injective (h0.trans (map_zero ι).symm))
  have hne : u * (u + 1) * (v * (v + 1)) ≠ 0 := by
    rw [hG₀] at hG_pt
    simpa [pt, MvPolynomial.eval₂_mul, MvPolynomial.eval₂_add] using hG_pt
  exact wagstaffCurveHasNontrivialPoint_of_affinePoint ho ⟨(u, v), hu, hv, hW_pt⟩ hne

/-- A plane-curve point-avoidance theorem for degrees `12` and `4` supplies
a nontrivial Wagstaff torus point for every sufficiently large odd exponent. -/
theorem exists_wagstaffCurveHasNontrivialPoint_cutoff_of_plane_point_avoiding
    (hplane : ∃ N : ℕ, ∀ (F : Type) [Field F] [Fintype F], N < Fintype.card F →
      ∀ f g : MvPolynomial (Fin 2) F, f.totalDegree ≤ 12 → g.totalDegree ≤ 4 →
        Irreducible (f.map (algebraMap F (AlgebraicClosure F))) → ¬ f ∣ g →
          ∃ x : Fin 2 → F, MvPolynomial.eval x f = 0 ∧ MvPolynomial.eval x g ≠ 0) :
    ∃ cutoff : ℕ, ∀ r ≥ cutoff, Odd r → WagstaffCurveHasNontrivialPoint r := by
  have : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  obtain ⟨B, hBdvd, hBirr, hBdeg⟩ := wagstaff_exists_geometricallyIrreducible_factor
  let G₀ : MvPolynomial (Fin 2) (ZMod 2) :=
    MvPolynomial.X 0 * (MvPolynomial.X 0 + 1) * (MvPolynomial.X 1 * (MvPolynomial.X 1 + 1))
  have hlin (s : Fin 2) :
      (MvPolynomial.X s + 1 : MvPolynomial (Fin 2) (ZMod 2)).totalDegree ≤ 1 :=
    (MvPolynomial.totalDegree_add _ _).trans (max_le (by simp) (by simp))
  have hp0 :
      (MvPolynomial.X 0 * (MvPolynomial.X 0 + 1) :
        MvPolynomial (Fin 2) (ZMod 2)).totalDegree ≤ 2 :=
    (MvPolynomial.totalDegree_mul _ _).trans (Nat.add_le_add (by simp) (hlin 0))
  have hp1 :
      (MvPolynomial.X 1 * (MvPolynomial.X 1 + 1) :
        MvPolynomial (Fin 2) (ZMod 2)).totalDegree ≤ 2 :=
    (MvPolynomial.totalDegree_mul _ _).trans (Nat.add_le_add (by simp) (hlin 1))
  have hG₀_deg : G₀.totalDegree ≤ 4 :=
    (MvPolynomial.totalDegree_mul _ _).trans (Nat.add_le_add hp0 hp1)
  let BK : MvPolynomial (Fin 2) K := MvPolynomial.map f₂ B
  let GK : MvPolynomial (Fin 2) K := MvPolynomial.map f₂ G₀
  have hBprime : Prime BK := UniqueFactorizationMonoid.irreducible_iff_prime.mp hBirr
  have hBK_dvd_W : BK ∣ MvPolynomial.map f₂ wagstaffAffinePolynomial :=
    map_dvd (MvPolynomial.map f₂) hBdvd
  have hW_zero :
      MvPolynomial.eval (fun _ : Fin 2 => (0 : K))
        (MvPolynomial.map f₂ wagstaffAffinePolynomial) = 1 := by
    rw [MvPolynomial.eval_map]
    exact wagstaffAffinePolynomial_eval₂_zero
  have hW_one :
      MvPolynomial.eval (fun _ : Fin 2 => (1 : K))
        (MvPolynomial.map f₂ wagstaffAffinePolynomial) = 1 := by
    rw [MvPolynomial.eval_map]
    exact wagstaffAffinePolynomial_eval₂_one
  have hBK_zero : MvPolynomial.eval (fun _ : Fin 2 => (0 : K)) BK ≠ 0 := by
    intro h0
    obtain ⟨C, hC⟩ := hBK_dvd_W
    have he := congrArg (MvPolynomial.eval (fun _ : Fin 2 => (0 : K))) hC
    rw [hW_zero, map_mul, h0, zero_mul] at he
    exact one_ne_zero he
  have hBK_one : MvPolynomial.eval (fun _ : Fin 2 => (1 : K)) BK ≠ 0 := by
    intro h1
    obtain ⟨C, hC⟩ := hBK_dvd_W
    have he := congrArg (MvPolynomial.eval (fun _ : Fin 2 => (1 : K))) hC
    rw [hW_one, map_mul, h1, zero_mul] at he
    exact one_ne_zero he
  have hdvd_deg1 {L : MvPolynomial (Fin 2) K} (hLdeg : L.totalDegree ≤ 1) (hL0 : L ≠ 0)
      (hd : BK ∣ L) (v : Fin 2 → K) (hv : MvPolynomial.eval v L = 0) :
      MvPolynomial.eval v BK = 0 := by
    obtain ⟨Q, rfl⟩ := hd
    have hQ0 : Q ≠ 0 := right_ne_zero_of_mul hL0
    have hBK_pos : 1 ≤ BK.totalDegree := by
      by_contra! h0
      have hd0 : BK.totalDegree = 0 := by omega
      have hC := MvPolynomial.totalDegree_eq_zero_iff_eq_C.mp hd0
      have hc0 : BK.coeff 0 ≠ 0 := fun hz => hBirr.ne_zero (by simpa [hz] using hC)
      refine hBirr.not_isUnit ?_
      change IsUnit BK
      rw [hC]
      exact (isUnit_iff_ne_zero.mpr hc0).map MvPolynomial.C
    rw [MvPolynomial.totalDegree_mul_of_isDomain hBirr.ne_zero hQ0] at hLdeg
    change 1 ≤ (MvPolynomial.map f₂ B).totalDegree at hBK_pos
    have hQdeg : Q.totalDegree = 0 := by omega
    have hQC := MvPolynomial.totalDegree_eq_zero_iff_eq_C.mp hQdeg
    have hQc0 : Q.coeff 0 ≠ 0 := fun hz => hQ0 (by simpa [hz] using hQC)
    rw [hQC, map_mul, MvPolynomial.eval_C] at hv
    exact (mul_eq_zero.mp hv).resolve_right hQc0
  have hX_ne (s : Fin 2) : (MvPolynomial.X s : MvPolynomial (Fin 2) K) ≠ 0 :=
    MvPolynomial.X_ne_zero s
  have hX1_ne (s : Fin 2) : (MvPolynomial.X s + 1 : MvPolynomial (Fin 2) K) ≠ 0 := by
    intro h0
    have he := congrArg (MvPolynomial.eval (fun _ : Fin 2 => (0 : K))) h0
    simp at he
  have hX1_deg (s : Fin 2) :
      (MvPolynomial.X s + 1 : MvPolynomial (Fin 2) K).totalDegree ≤ 1 :=
    (MvPolynomial.totalDegree_add _ _).trans (max_le (by simp) (by simp))
  have hndvd_K : ¬ BK ∣ GK := by
    have hGK : GK = MvPolynomial.X 0 * (MvPolynomial.X 0 + 1) *
        (MvPolynomial.X 1 * (MvPolynomial.X 1 + 1)) := by
      simp [GK, G₀]
    rw [hGK]
    intro hdvd
    rcases hBprime.dvd_or_dvd hdvd with h01 | h11
    · rcases hBprime.dvd_or_dvd h01 with h0 | h1
      · exact hBK_zero (hdvd_deg1 (by simp) (hX_ne 0) h0 _ (by simp))
      · exact hBK_one (hdvd_deg1 (hX1_deg 0) (hX1_ne 0) h1 _
          (by simp [CharTwo.add_self_eq_zero]))
    · rcases hBprime.dvd_or_dvd h11 with h0 | h1
      · exact hBK_zero (hdvd_deg1 (by simp) (hX_ne 1) h0 _ (by simp))
      · exact hBK_one (hdvd_deg1 (hX1_deg 1) (hX1_ne 1) h1 _
          (by simp [CharTwo.add_self_eq_zero]))
  obtain ⟨N, hN⟩ := hplane
  refine ⟨N + 1, fun r hr ho => ?_⟩
  have hr0 : r ≠ 0 := by omega
  let _ : Fintype (GaloisField 2 r) := Fintype.ofFinite (GaloisField 2 r)
  have hcardF : Fintype.card (GaloisField 2 r) = 2 ^ r := by
    rw [Module.card_eq_pow_finrank (K := ZMod 2) (V := GaloisField 2 r), ZMod.card,
      GaloisField.finrank 2 hr0]
  have hNlt : N < Fintype.card (GaloisField 2 r) := by
    rw [hcardF]
    exact (by omega : N < r).trans Nat.lt_two_pow_self
  exact wagstaff_point_of_finite_field_step hBdvd hBirr hBdeg rfl hG₀_deg hndvd_K hN
    (GaloisField 2 r) hcardF hNlt ho

end LightsOutNumberTheory
