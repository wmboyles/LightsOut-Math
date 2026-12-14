import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.MvPolynomial.Degrees
import Mathlib.Algebra.MvPolynomial.Eval
import Mathlib.FieldTheory.IsAlgClosed.AlgebraicClosure
import Mathlib.Tactic.ComputeDegree
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-! The affine-curve reduction in Andries E. Brouwer, *Button Madness*
(following notes by Aart Blokhuis), 2015 revision, Theorem 3.6, p. 3:
<https://aeb.win.tue.nl/preprints/madaart2c.pdf#page=3>.

We formalize the divisor-three change of variables and the implication
from an affine point-count bound to torus points. The geometric bound
itself is an explicit hypothesis, not an axiom. -/

namespace LightsOutNumberTheory

open Polynomial

local notation "K" => AlgebraicClosure (ZMod 2)

/-- The torus point sought in the proof of Theorem 3.6 for divisor three. -/
def WagstaffCurveHasPoint (r : ℕ) : Prop :=
  ∃ x y : K, x ^ (2 ^ r + 1) = 1 ∧ y ^ (2 ^ r + 1) = 1 ∧
    (x ^ 3 + (x ^ 3)⁻¹) + (y ^ 3 + (y ^ 3)⁻¹) = 1

/-- Both cubes are nonidentity, as needed for bounded grids at composite indices. -/
def WagstaffCurveHasNontrivialPoint (r : ℕ) : Prop :=
  ∃ x y : K, x ^ (2 ^ r + 1) = 1 ∧ y ^ (2 ^ r + 1) = 1 ∧
    x ^ 3 ≠ 1 ∧ y ^ 3 ≠ 1 ∧ (x ^ 3 + (x ^ 3)⁻¹) + (y ^ 3 + (y ^ 3)⁻¹) = 1

private def wagstaffDenom {R : Type*} [Semiring R] (u : R) : R :=
  u ^ 2 + u + 1

/-- Clear denominators in `(A⁻³ + A⁻¹) + (B⁻³ + B⁻¹) = 1`,
where `A = U² + U + 1` and `B = V² + V + 1`. For an odd exponent the
constant `1` has absolute trace one, as required in Theorem 3.6. -/
noncomputable def wagstaffAffinePolynomial : MvPolynomial (Fin 2) (ZMod 2) :=
  let A := wagstaffDenom (MvPolynomial.X 0)
  let B := wagstaffDenom (MvPolynomial.X 1)
  A ^ 3 * B ^ 3 + (A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3

/-- The affine polynomial for the divisor-three case has total degree at most twelve. -/
theorem wagstaffAffinePolynomial_totalDegree_le : wagstaffAffinePolynomial.totalDegree ≤ 12 := by
  have h (s : Fin 2) :
      (wagstaffDenom (MvPolynomial.X s : MvPolynomial (Fin 2) (ZMod 2))).totalDegree ≤ 2 := by
    unfold wagstaffDenom
    refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ (by simp))
    refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ (by simp))
    exact (MvPolynomial.totalDegree_pow _ _).trans (by simp)
  let A := wagstaffDenom (MvPolynomial.X 0 : MvPolynomial (Fin 2) (ZMod 2))
  let B := wagstaffDenom (MvPolynomial.X 1 : MvPolynomial (Fin 2) (ZMod 2))
  change (A ^ 3 * B ^ 3 + (A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3).totalDegree ≤ 12
  have hpow (P : MvPolynomial (Fin 2) (ZMod 2)) (hP : P.totalDegree ≤ 2) (k : ℕ) :
      (P ^ k).totalDegree ≤ 2 * k := by
    rw [mul_comm 2 k]
    exact (MvPolynomial.totalDegree_pow _ _).trans (Nat.mul_le_mul_left _ hP)
  have hsum (P : MvPolynomial (Fin 2) (ZMod 2)) (hP : P.totalDegree ≤ 2) :
      (P ^ 2 + 1).totalDegree ≤ 4 :=
    (MvPolynomial.totalDegree_add _ _).trans (max_le (hpow P hP 2) (by simp))
  refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_)
  · refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ ?_)
    · exact (MvPolynomial.totalDegree_mul _ _).trans
        (Nat.add_le_add (hpow A (h 0) 3) (hpow B (h 1) 3))
    · exact (MvPolynomial.totalDegree_mul _ _).trans
        ((Nat.add_le_add (hsum A (h 0)) (hpow B (h 1) 3)).trans (by decide))
  · exact (MvPolynomial.totalDegree_mul _ _).trans
      ((Nat.add_le_add (hsum B (h 1)) (hpow A (h 0) 3)).trans (by decide))

/-- A point on a binary affine plane curve over `𝔽_(2^r)`, represented using
Frobenius-fixed coordinates in the algebraic closure. -/
def BinaryAffinePoint (F : MvPolynomial (Fin 2) (ZMod 2)) (r : ℕ) :=
  {uv : K × K // uv.1 ^ (2 ^ r) = uv.1 ∧ uv.2 ^ (2 ^ r) = uv.2 ∧
    F.eval₂ (ZMod.castHom (dvd_refl 2) K)
      (fun i => if i = 0 then uv.1 else uv.2) = 0}

/-- The affine points on the Wagstaff curve. -/
abbrev WagstaffAffinePoint (r : ℕ) := BinaryAffinePoint wagstaffAffinePolynomial r

private theorem cubic_parameter : ∃ w : K, w ^ 2 = w + 1 := by
  let P : K[X] := X ^ 2 + X + 1
  have hd : P.degree = 2 := by
    dsimp [P]
    compute_degree <;> simp
  obtain ⟨w, hw⟩ := IsAlgClosed.exists_root P (by rw [hd]; decide)
  have he : w ^ 2 + w + 1 = 0 := by simpa [P, IsRoot.def] using hw
  exact ⟨w, CharTwo.add_eq_zero.mp (by simpa only [add_assoc] using he)⟩

private theorem cubic_parameter_frobenius {w : K} (hw : w ^ 2 = w + 1)
    {r : ℕ} (hr : Odd r) : w ^ (2 ^ r) = w + 1 := by
  have h4 : w ^ 4 = w := by
    calc
      w ^ 4 = (w ^ 2) ^ 2 := by rw [← pow_mul]
      _ = (w + 1) ^ 2 := congrArg (· ^ (2 : ℕ)) hw
      _ = w ^ 2 + 1 := by rw [CharTwo.add_sq, one_pow]
      _ = w := by rw [hw, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  obtain ⟨k, rfl⟩ := hr
  have h (k : ℕ) : w ^ (4 ^ k) = w := by
    induction k with
    | zero => simp
    | succ k ih => rw [pow_succ, pow_mul, ih, h4]
  rw [pow_succ, pow_mul, show (2 : ℕ) ^ (2 * k) = 4 ^ k by rw [pow_mul]; rfl, h, hw]

private theorem torus_parameter {w : K} (hw : w ^ 2 = w + 1)
    {r : ℕ} (hr : Odd r) {u : K} (hu : u ^ (2 ^ r) = u) :
    wagstaffDenom u ≠ 0 ∧
      ∃ t : K, t ^ (2 ^ r + 1) = 1 ∧ t + t⁻¹ = (wagstaffDenom u)⁻¹ := by
  let a := u + w
  have ha : a ^ (2 ^ r) = a + 1 := by
    dsimp [a]
    rw [add_pow_char_pow, hu, cubic_parameter_frobenius hw hr, add_assoc]
  have ha0 : a ≠ 0 := by
    intro he
    simp [he, zero_pow (by positivity : 2 ^ r ≠ 0)] at ha
  have ha1 : a + 1 ≠ 0 := by rw [← ha]; exact pow_ne_zero _ ha0
  have ha1q : (a + 1) ^ (2 ^ r) = a := by
    rw [add_pow_char_pow, one_pow, ha, add_assoc, CharTwo.add_self_eq_zero, add_zero]
  have hw1 : w ^ 2 + w = 1 := by
    rw [hw, add_right_comm, CharTwo.add_self_eq_zero, zero_add]
  have hA : wagstaffDenom u = a * (a + 1) := by
    rw [mul_add, ← pow_two, mul_one]
    dsimp [a, wagstaffDenom]
    rw [CharTwo.add_sq]
    calc
      _ = u ^ 2 + u + (w ^ 2 + w) := by rw [hw1]
      _ = _ := by ring
  refine ⟨hA ▸ mul_ne_zero ha0 ha1, a / (a + 1), ?_, ?_⟩
  · rw [pow_succ, div_pow, ha, ha1q, ← inv_div]
    exact inv_mul_cancel₀ (div_ne_zero ha0 ha1)
  · rw [inv_div, hA, ← one_div]
    calc
      a / (a + 1) + (a + 1) / a = (a ^ 2 + (a + 1) ^ 2) / (a * (a + 1)) := by
        field_simp [ha0, ha1]
      _ = 1 / (a * (a + 1)) := by
        rw [show (a + 1) ^ 2 = a ^ 2 + 1 by rw [CharTwo.add_sq, one_pow],
          ← add_assoc, CharTwo.add_self_eq_zero, zero_add]

private theorem cube_trace {t A : K} (ht : t ≠ 0) (hA : A ≠ 0)
    (he : t + t⁻¹ = A⁻¹) : t ^ 3 + (t ^ 3)⁻¹ = (A ^ 2 + 1) / A ^ 3 := by
  have hmix : t ^ 2 * t⁻¹ = t := by rw [pow_two, mul_assoc, mul_inv_cancel₀ ht, mul_one]
  have hmix' : (t⁻¹) ^ 2 * t = t⁻¹ := by
    rw [pow_two, mul_assoc, inv_mul_cancel₀ ht, mul_one]
  have hcube : (t + t⁻¹) ^ 3 = (t ^ 3 + (t ^ 3)⁻¹) + (t + t⁻¹) := by
    rw [pow_succ, CharTwo.add_sq, add_mul, mul_add, mul_add, hmix, hmix',
      ← pow_succ, ← pow_succ, inv_pow]
    ring
  calc
    _ = (t + t⁻¹) ^ 3 + (t + t⁻¹) := by
      rw [hcube, add_assoc, CharTwo.add_self_eq_zero, add_zero]
    _ = _ := by rw [he]; field_simp [hA]; ring

private theorem affinePoint_eq {r : ℕ} (P : WagstaffAffinePoint r) :
    let A := wagstaffDenom P.val.1
    let B := wagstaffDenom P.val.2
    A ^ 3 * B ^ 3 + (A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3 = 0 := by
  simpa [wagstaffAffinePolynomial, wagstaffDenom, MvPolynomial.eval₂_add,
    MvPolynomial.eval₂_mul, MvPolynomial.eval₂_pow] using P.property.2.2

private theorem torus_pair_of_affinePoint {r : ℕ} (hr : Odd r)
    (P : WagstaffAffinePoint r) :
    ∃ x y : K, x ^ (2 ^ r + 1) = 1 ∧ y ^ (2 ^ r + 1) = 1 ∧
      (x ^ 3 + (x ^ 3)⁻¹) + (y ^ 3 + (y ^ 3)⁻¹) = 1 ∧
      (wagstaffDenom P.val.1 ≠ 1 → x ^ 3 ≠ 1) ∧
      (wagstaffDenom P.val.2 ≠ 1 → y ^ 3 ≠ 1) := by
  have hzero := affinePoint_eq P
  obtain ⟨⟨u, v⟩, hu, hv, hP⟩ := P
  obtain ⟨w, hw⟩ := cubic_parameter
  obtain ⟨hA, x, hx, hxtrace⟩ := torus_parameter hw hr hu
  obtain ⟨hB, y, hy, hytrace⟩ := torus_parameter hw hr hv
  let A := wagstaffDenom u
  let B := wagstaffDenom v
  change A ^ 3 * B ^ 3 + (A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3 = 0 at hzero
  have hdiv : (A ^ 2 + 1) / A ^ 3 + (B ^ 2 + 1) / B ^ 3 = 1 := by
    have hprod := CharTwo.add_eq_zero.mp (by
      simpa only [add_assoc] using hzero : A ^ 3 * B ^ 3 +
        ((A ^ 2 + 1) * B ^ 3 + (B ^ 2 + 1) * A ^ 3) = 0)
    have hA' : A ≠ 0 := hA
    have hB' : B ≠ 0 := hB
    field_simp [hA', hB']
    linear_combination -hprod
  have hne {z : K} (hz : z ^ (2 ^ r + 1) = 1) : z ≠ 0 := by
    rintro rfl
    simp at hz
  have hxc := cube_trace (hne hx) hA hxtrace
  have hyc := cube_trace (hne hy) hB hytrace
  have hnontrivial {z D : K} (hD : D ≠ 0)
      (hc : z ^ 3 + (z ^ 3)⁻¹ = (D ^ 2 + 1) / D ^ 3)
      (hD1 : D ≠ 1) : z ^ 3 ≠ 1 := by
    intro he
    have hnum : D ^ 2 + 1 = 0 := by
      have h := hc.symm
      simpa [he, CharTwo.add_self_eq_zero, pow_ne_zero _ hD] using h
    apply hD1
    exact CharTwo.sq_injective (by simpa only [one_pow] using CharTwo.add_eq_zero.mp hnum)
  exact ⟨x, y, hx, hy, by rw [hxc, hyc, hdiv],
    hnontrivial hA hxc, hnontrivial hB hyc⟩

/-- A point on the affine model gives a point on the torus in odd extension degree. -/
theorem wagstaffCurveHasPoint_of_affinePoint {r : ℕ} (hr : Odd r)
    (P : WagstaffAffinePoint r) : WagstaffCurveHasPoint r := by
  obtain ⟨x, y, hx, hy, he, _, _⟩ := torus_pair_of_affinePoint hr P
  exact ⟨x, y, hx, hy, he⟩

private theorem wagstaffDenom_eq_one {u : K} (h : wagstaffDenom u = 1) :
    u = 0 ∨ u = 1 := by
  have he : u * (u + 1) = 0 := by
    change (u ^ 2 + u) + 1 = 1 at h
    rw [mul_add, ← pow_two, mul_one]
    exact add_right_cancel (h.trans (zero_add (1 : K)).symm)
  exact (mul_eq_zero.mp he).imp id CharTwo.add_eq_zero.mp

/-- An affine point outside `{0, 1} × K ∪ K × {0, 1}` gives a nontrivial torus point. -/
theorem wagstaffCurveHasNontrivialPoint_of_affinePoint {r : ℕ} (hr : Odd r)
    (P : WagstaffAffinePoint r)
    (hne : P.val.1 * (P.val.1 + 1) * (P.val.2 * (P.val.2 + 1)) ≠ 0) :
    WagstaffCurveHasNontrivialPoint r := by
  obtain ⟨x, y, hx, hy, he, hx1, hy1⟩ := torus_pair_of_affinePoint hr P
  have hu1 : wagstaffDenom P.val.1 ≠ 1 := by
    intro hu
    rcases wagstaffDenom_eq_one hu with h0 | h1
    · exact hne (by simp [h0])
    · exact hne (by simp [h1, CharTwo.add_self_eq_zero])
  have hv1 : wagstaffDenom P.val.2 ≠ 1 := by
    intro hv
    rcases wagstaffDenom_eq_one hv with h0 | h1
    · exact hne (by simp [h0])
    · exact hne (by simp [h1, CharTwo.add_self_eq_zero])
  exact ⟨x, y, hx, hy, hx1 hu1, hy1 hv1, he⟩

theorem wagstaffAffinePolynomial_eval₂_zero :
    wagstaffAffinePolynomial.eval₂ (ZMod.castHom (dvd_refl 2) K) (fun _ => (0 : K)) = 1 := by
  simp [wagstaffAffinePolynomial, wagstaffDenom, CharTwo.add_self_eq_zero]

theorem wagstaffAffinePolynomial_eval₂_one :
    wagstaffAffinePolynomial.eval₂ (ZMod.castHom (dvd_refl 2) K) (fun _ => (1 : K)) = 1 := by
  simp [wagstaffAffinePolynomial, wagstaffDenom, CharTwo.add_self_eq_zero]

private theorem exists_nondegenerate_affine_point {r : ℕ}
    (hcount : 24 < Nat.card (WagstaffAffinePoint r)) :
    ∃ P : WagstaffAffinePoint r, wagstaffDenom P.val.1 ≠ 1 ∧ wagstaffDenom P.val.2 ≠ 1 := by
  classical
  by_contra! h
  let D : K[X] := X ^ 2 + X + 1
  let Q := D ^ 3 + D ^ 2 + 1
  have hD : D.natDegree = 2 := by dsimp [D]; compute_degree; simp
  have hQdeg : Q.natDegree = 6 := by
    have h3 : (D ^ 3).natDegree = 6 := by rw [natDegree_pow, hD]
    have h2 : (D ^ 2).natDegree = 4 := by rw [natDegree_pow, hD]
    have h32 : (D ^ 3 + D ^ 2).natDegree = 6 := by
      rw [natDegree_add_eq_left_of_natDegree_lt (by omega), h3]
    change (D ^ 3 + D ^ 2 + 1).natDegree = 6
    rw [natDegree_add_eq_left_of_natDegree_lt (by simp [h32]), h32]
  have hQ : Q ≠ 0 := by intro he; simp [he] at hQdeg
  let R := Q.roots.toFinset
  let Z : Finset K := {0, 1}
  have hz {u : K} (hu : wagstaffDenom u = 1) : u ∈ Z := by
    simpa [Z, or_comm] using wagstaffDenom_eq_one hu
  have hroot {v : K} (hv : (wagstaffDenom v) ^ 3 + ((wagstaffDenom v) ^ 2 + 1) = 0) :
      v ∈ R := by
    rw [Multiset.mem_toFinset, mem_roots hQ, IsRoot.def]
    simpa [Q, D, wagstaffDenom, add_assoc] using hv
  have hleft (P : WagstaffAffinePoint r) (hu : wagstaffDenom P.val.1 = 1) :
      P.val.2 ∈ R := by
    apply hroot
    have he := affinePoint_eq P
    dsimp only at he
    simpa [hu, CharTwo.add_self_eq_zero] using he
  have hright (P : WagstaffAffinePoint r) (hv : wagstaffDenom P.val.2 = 1) :
      P.val.1 ∈ R := by
    apply hroot
    have he := affinePoint_eq P
    dsimp only at he
    simpa [hv, CharTwo.add_self_eq_zero] using he
  let f (P : WagstaffAffinePoint r) : (Z × R) ⊕ (R × Z) :=
    if hP : wagstaffDenom P.val.1 = 1 then
      Sum.inl (⟨P.val.1, hz hP⟩, ⟨P.val.2, hleft P hP⟩)
    else
      let hP' := h P hP
      Sum.inr (⟨P.val.1, hright P hP'⟩, ⟨P.val.2, hz hP'⟩)
  have hf : Function.Injective f := by
    intro P Q he
    let g : (Z × R) ⊕ (R × Z) → K × K :=
      Sum.elim (fun a => (a.1.val, a.2.val)) (fun a => (a.1.val, a.2.val))
    have hg (P : WagstaffAffinePoint r) : g (f P) = P.val := by
      unfold f
      split <;> rfl
    apply Subtype.ext
    simpa only [hg] using congrArg g he
  have hc := Nat.card_le_card_of_injective f hf
  have hR : R.card ≤ 6 := (Multiset.toFinset_card_le _).trans (hQdeg ▸ Q.card_roots')
  have hZ : Z.card = 2 := by simp [Z]
  have hsize : Nat.card ((Z × R) ⊕ (R × Z)) = 2 * R.card + R.card * 2 := by
    simp [Nat.card_eq_fintype_card, hZ]
  rw [hsize] at hc
  omega

/-- A sufficient affine point-count estimate for the divisor-three case of
Theorem 3.6. It is the usual plane-curve lower bound with degree twelve,
rounding the square-root error up to `2^((r+1)/2)` for odd `r`. -/
def WagstaffAffinePointCountBound : Prop :=
  ∀ r : ℕ, 15 ≤ r → Odd r →
    2 ^ r + 1 ≤ Nat.card (WagstaffAffinePoint r) + 110 * 2 ^ ((r + 1) / 2) + 12

/-- The affine estimate gives nonidentity cubes for every odd exponent at least fifteen. -/
theorem wagstaffCurveHasNontrivialPoint_of_affine_bound (hbound : WagstaffAffinePointCountBound)
    {r : ℕ} (hr : 15 ≤ r) (ho : Odd r) : WagstaffCurveHasNontrivialPoint r := by
  have hcount := hbound r hr ho
  have hpos : 24 < Nat.card (WagstaffAffinePoint r) := by
    obtain ⟨k, rfl⟩ := ho
    have hk : 7 ≤ k := by omega
    have hpow : 128 ≤ (2 : ℕ) ^ k := Nat.pow_le_pow_right (n := 2) (by decide) hk
    have hmul := Nat.mul_le_mul_right (2 ^ k) hpow
    have hhalf : (2 * k + 1 + 1) / 2 = k + 1 := by omega
    have hq : 2 ^ (2 * k + 1) = 2 * ((2 : ℕ) ^ k) ^ 2 := by
      rw [pow_succ', mul_comm 2 k, pow_mul]
    rw [hhalf, hq, pow_succ' (2 : ℕ) k] at hcount
    nlinarith
  obtain ⟨P, hP₁, hP₂⟩ := exists_nondegenerate_affine_point hpos
  obtain ⟨x, y, hx, hy, he, hx1, hy1⟩ := torus_pair_of_affinePoint ho P
  exact ⟨x, y, hx, hy, hx1 hP₁, hy1 hP₂, he⟩

/-- The affine estimate suffices with the explicit odd-exponent cutoff `15`. -/
theorem wagstaffCurveHasPoint_of_affine_bound (hbound : WagstaffAffinePointCountBound)
    {r : ℕ} (hr : 15 ≤ r) (ho : Odd r) : WagstaffCurveHasPoint r := by
  obtain ⟨x, y, hx, hy, _, _, he⟩ := wagstaffCurveHasNontrivialPoint_of_affine_bound hbound hr ho
  exact ⟨x, y, hx, hy, he⟩

end LightsOutNumberTheory
