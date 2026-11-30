import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.RingTheory.AdjoinRoot
import LightsOut.Grid
import LightsOut.GridFibonacciPolynomial

/-! Sutner's Fibonacci-polynomial formula for rectangular Lights Out grids. -/

open Polynomial GridFibonacci

private abbrev Column (n : ℕ) := Fin n → ZMod 2

private noncomputable def pathOperator (n : ℕ) : Module.End (ZMod 2) (Column n) := by
  classical
  exact adjVec (SimpleGraph.pathGraph n)

private theorem pathOperator_apply (n : ℕ) (u : Column n) (i : Fin n) :
    pathOperator n u i = MirroredPath.pathAdj n u i := rfl

private noncomputable def fibAt {n : ℕ} (T : Module.End (ZMod 2) (Column n)) (k : ℕ) :
    Module.End (ZMod 2) (Column n) :=
  aeval T (fib k)

@[simp] private theorem fibAt_zero {n : ℕ} (T : Module.End (ZMod 2) (Column n)) :
    fibAt T 0 = 0 := by simp [fibAt]

@[simp] private theorem fibAt_one {n : ℕ} (T : Module.End (ZMod 2) (Column n)) (u : Column n) :
    fibAt T 1 u = u := by simp [fibAt]

private theorem fibAt_add_two {n : ℕ} (T : Module.End (ZMod 2) (Column n))
    (k : ℕ) (u : Column n) :
    fibAt T (k + 2) u = T (fibAt T (k + 1) u) + fibAt T k u := by
  simp [fibAt, fib_add_two, Module.End.mul_apply, LinearMap.add_apply]

/-! The kernel is determined by the first column and the far zero boundary. -/

/-- Number the actual positions from `1` and extend by zero at both ends. -/
private def padded {W : Type*} [Zero W] {m : ℕ} (u : Fin m → W) : ℕ → W
  | 0 => 0
  | j + 1 => if h : j < m then u ⟨j, h⟩ else 0

@[simp] private theorem padded_succ {W : Type*} [Zero W] {m : ℕ} (u : Fin m → W) (j : Fin m) :
    padded u (j.val + 1) = u j := by simp [padded, j.isLt]

private theorem pathAdj_padded {m : ℕ} (u : Column m) (j : Fin m) :
    MirroredPath.pathAdj m u j = padded u j.val + padded u (j.val + 2) := by
  rw [MirroredPath.pathAdj_eq]
  obtain ⟨_ | k, hk⟩ := j
  · simp [padded]
  · have h : k < m := by omega
    simp [padded, h]

private def columns {n m : ℕ} (x : Fin n × Fin m → ZMod 2) : ℕ → Column n :=
  padded (fun j i => x (i, j))

private theorem columns_apply {n m : ℕ} (x : Fin n × Fin m → ZMod 2) (k : ℕ) (i : Fin n) :
    columns x k i = padded (fun j => x (i, j)) k := by
  cases k with
  | zero => rfl
  | succ k =>
      simp only [columns, padded]
      split <;> rfl

private theorem gridPhi_columns {n m : ℕ} (x : Fin n × Fin m → ZMod 2) (i : Fin n) (j : Fin m) :
    gridPhi n m x (i, j) =
      ((1 + pathOperator n) (columns x (j.val + 1)) + columns x j.val +
        columns x (j.val + 2)) i := by
  have hc : columns x (j.val + 1) = fun a => x (a, j) := padded_succ _ _
  rw [hc, gridPhi_apply, pathAdj_padded (fun b => x (i, b)) j]
  simp only [LinearMap.add_apply, Module.End.one_apply, pathOperator_apply, Pi.add_apply,
    columns_apply, ← add_assoc]

private theorem quiet_iff_columns {n m : ℕ} (x : Fin n × Fin m → ZMod 2) :
    gridPhi n m x = 0 ↔
      ∀ j : Fin m, columns x (j.val + 2) =
        (1 + pathOperator n) (columns x (j.val + 1)) + columns x j.val := by
  constructor
  · intro hx j
    funext i
    have h := congrFun hx (i, j)
    rw [gridPhi_columns, Pi.add_apply, Pi.zero_apply, add_eq_zero_iff_eq_neg, CharTwo.neg_eq] at h
    exact h.symm
  · intro hx
    funext ⟨i, j⟩
    rw [gridPhi_columns, hx j, Pi.add_apply, CharTwo.add_self_eq_zero]
    rfl

private noncomputable def fillColumns (n m : ℕ) :
    Column n →ₗ[ZMod 2] (Fin n × Fin m → ZMod 2) where
  toFun u ij := fibAt (1 + pathOperator n) (ij.2.val + 1) u ij.1
  map_add' u v := by
    funext ⟨i, j⟩
    rw [map_add]
    rfl
  map_smul' a u := by
    funext ⟨i, j⟩
    rw [map_smul]
    rfl

private theorem columns_fillColumns {n m : ℕ} {u : Column n}
    (hu : fibAt (1 + pathOperator n) (m + 1) u = 0) (k : ℕ) (hk : k ≤ m + 1) :
    columns (fillColumns n m u) k = fibAt (1 + pathOperator n) k u := by
  cases k with
  | zero => simp [columns, padded]
  | succ k =>
      by_cases h : k < m
      · simp [columns, padded, h, fillColumns]
      · obtain rfl : k = m := by omega
        simp [columns, padded, hu]

private noncomputable def fillQuiet (n m : ℕ) :
    (fibAt (1 + pathOperator n) (m + 1)).ker →ₗ[ZMod 2] (gridPhi n m).ker :=
  ((fillColumns n m).domRestrict _).codRestrict _ fun u => by
    have hu := LinearMap.mem_ker.mp u.2
    change gridPhi n m (fillColumns n m u.1) = 0
    rw [quiet_iff_columns]
    intro j
    have := j.isLt
    rw [columns_fillColumns hu _ (by omega), columns_fillColumns hu _ (by omega),
      columns_fillColumns hu _ (by omega), fibAt_add_two]

private noncomputable def quietEquiv (n m : ℕ) :
    (fibAt (1 + pathOperator n) (m + 2)).ker ≃ₗ[ZMod 2] (gridPhi n (m + 1)).ker :=
  LinearEquiv.ofBijective (fillQuiet n (m + 1)) (by
    constructor
    · intro u v huv
      apply Subtype.ext
      funext i
      have h := congrFun (congrArg Subtype.val huv) (i, (0 : Fin (m + 1)))
      simpa [fillQuiet, fillColumns] using h
    · intro x
      let u := columns x.1 1
      have hquiet := (quiet_iff_columns x.1).mp (LinearMap.mem_ker.mp x.2)
      have hcols : ∀ k ≤ m + 2, columns x.1 k = fibAt (1 + pathOperator n) k u := by
        intro k
        induction k using Nat.twoStepInduction with
        | zero => intro _; simp [columns, padded]
        | one => intro _; simp [u]
        | more k ih ih1 =>
            intro hk
            rw [fibAt_add_two, ← ih (by omega), ← ih1 (by omega)]
            exact hquiet ⟨k, by omega⟩
      have hu : fibAt (1 + pathOperator n) (m + 2) u = 0 := by
        rw [← hcols _ le_rfl]
        simp [columns, padded]
      refine ⟨⟨u, LinearMap.mem_ker.mpr hu⟩, ?_⟩
      apply Subtype.ext
      funext ⟨i, j⟩
      change fibAt (1 + pathOperator n) (j.val + 1) u i = x.1 (i, j)
      have := j.isLt
      rw [← hcols _ (by omega), columns_apply, padded_succ])

/-! Path adjacency is multiplication by `X` modulo `fib (n + 1)`. -/

private def pathUnit (n k : ℕ) : Column n :=
  fun i => if i.val + 1 = k then 1 else 0

private theorem pathUnit_end (n : ℕ) : pathUnit n (n + 1) = 0 := by
  funext i
  simp [pathUnit, i.isLt.ne]

private theorem pathOperator_unit {n : ℕ} (j : Fin n) :
    pathOperator n (pathUnit n (j.val + 1)) = pathUnit n j.val + pathUnit n (j.val + 2) := by
  classical
  funext i
  rw [pathOperator_apply]
  unfold MirroredPath.pathAdj
  rw [Finset.sum_eq_single j]
  · have he : i.val + 1 = j.val + 2 ↔ j.val + 1 = i.val := by omega
    simp only [pathUnit, SimpleGraph.pathGraph_adj, Pi.add_apply, he, ↓reduceIte]
    by_cases h₁ : i.val + 1 = j.val
    · have h₂ : j.val + 1 ≠ i.val := by omega
      simp [h₁, h₂]
    · simp [h₁]
  · intro k _ hkj
    have he : k.val ≠ j.val := fun h => hkj (Fin.ext h)
    simp [pathUnit, he]
  · simp

private theorem fibAt_pathUnit (n : ℕ) (k : ℕ) :
    k ≤ n + 1 → fibAt (pathOperator n) k (pathUnit n 1) = pathUnit n k := by
  induction k using Nat.twoStepInduction with
  | zero => intro _; ext i; simp [pathUnit]
  | one => intro _; simp
  | more k ih ih1 =>
      intro hk
      rw [fibAt_add_two, ih1 (by omega), ih (by omega), pathOperator_unit ⟨k, by omega⟩]
      ext i
      rw [Pi.add_apply, Pi.add_apply, add_right_comm, CharTwo.add_self_eq_zero, zero_add]

private noncomputable def pathEval (n : ℕ) : (ZMod 2)[X] →ₗ[ZMod 2] Column n :=
  (LinearMap.applyₗ (pathUnit n 1)).comp (aeval (pathOperator n)).toLinearMap

private noncomputable def pathModel (n : ℕ) : AdjoinRoot (fib (n + 1)) →ₗ[ZMod 2] Column n := by
  let I : Ideal (ZMod 2)[X] := Ideal.span {fib (n + 1)}
  have hI : I.restrictScalars (ZMod 2) ≤ (pathEval n).ker := by
    intro p hp
    obtain ⟨q, rfl⟩ := Ideal.mem_span_singleton.mp (show p ∈ I from hp)
    change aeval (pathOperator n) (fib (n + 1) * q) (pathUnit n 1) = 0
    rw [mul_comm, map_mul, Module.End.mul_apply]
    change aeval (pathOperator n) q (fibAt (pathOperator n) (n + 1) (pathUnit n 1)) = 0
    rw [fibAt_pathUnit n _ le_rfl, pathUnit_end, map_zero]
  exact ((I.restrictScalars _).liftQ (pathEval n) hI).comp
    (Submodule.Quotient.restrictScalarsEquiv _ I).symm.toLinearMap

private theorem pathModel_mk (n : ℕ) (p : (ZMod 2)[X]) :
    pathModel n (AdjoinRoot.mk _ p) = aeval (pathOperator n) p (pathUnit n 1) := rfl

private theorem pathModel_surjective (n : ℕ) : Function.Surjective (pathModel n) := by
  classical
  apply LinearMap.range_eq_top.mp
  apply top_unique
  rw [← (Pi.basisFun (ZMod 2) (Fin n)).span_eq]
  apply Submodule.span_le.mpr
  rintro _ ⟨i, rfl⟩
  refine ⟨AdjoinRoot.mk _ (fib (i.val + 1)), ?_⟩
  rw [pathModel_mk]
  change fibAt (pathOperator n) (i.val + 1) (pathUnit n 1) = _
  rw [fibAt_pathUnit _ _ (by have := i.isLt; omega)]
  ext j
  simp [Pi.basisFun_apply, Pi.single_apply, pathUnit, Fin.ext_iff, eq_comm]

private noncomputable def pathEquiv (n : ℕ) : AdjoinRoot (fib (n + 1)) ≃ₗ[ZMod 2] Column n := by
  have := (fib_succ_isMonicOfDegree n).monic.finite_adjoinRoot
  have hdim : Module.finrank (ZMod 2) (AdjoinRoot (fib (n + 1))) =
      Module.finrank (ZMod 2) (Column n) := by
    change Module.finrank (ZMod 2) ((ZMod 2)[X] ⧸ Ideal.span {fib (n + 1)}) = _
    rw [finrank_quotient_span_eq_natDegree, (fib_succ_isMonicOfDegree n).natDegree_eq,
      Module.finrank_fin_fun]
  exact LinearEquiv.ofBijective (pathModel n)
    ⟨(LinearMap.injective_iff_surjective_of_finrank_eq_finrank hdim).mpr (pathModel_surjective n),
      pathModel_surjective n⟩

private theorem pathModel_mul (n : ℕ) (Q : (ZMod 2)[X]) (z : AdjoinRoot (fib (n + 1))) :
    pathModel n (AdjoinRoot.mk _ Q * z) = aeval (pathOperator n) Q (pathModel n z) := by
  obtain ⟨p, rfl⟩ := AdjoinRoot.mk_surjective z
  rw [← map_mul (AdjoinRoot.mk _), pathModel_mk, pathModel_mk, map_mul, Module.End.mul_apply]

/-- The cokernel of multiplication by `Q` modulo `P` is the quotient by
`gcd P Q`. Rank-nullity gives the same dimension for the kernel. -/
private theorem finrank_ker_quotient_mul (P Q : (ZMod 2)[X]) (hP : P.Monic) :
    Module.finrank (ZMod 2) (LinearMap.mulLeft (ZMod 2) (AdjoinRoot.mk P Q)).ker =
      (gcd P Q).natDegree := by
  let G := gcd P Q
  have hle : (Ideal.span {P} : Ideal (ZMod 2)[X]) ≤ Ideal.span {G} :=
    (Ideal.span_singleton_le_iff_mem _).mpr (Ideal.mem_span_singleton.mpr (gcd_dvd_left P Q))
  let f : AdjoinRoot P →ₗ[ZMod 2] AdjoinRoot G := (Ideal.Quotient.factorₐ (ZMod 2) hle).toLinearMap
  let μ := LinearMap.mulLeft (ZMod 2) (AdjoinRoot.mk P Q)
  have hf (p : (ZMod 2)[X]) : f (AdjoinRoot.mk P p) = AdjoinRoot.mk G p := rfl
  have he : LinearMap.range μ = f.ker := by
    ext z
    obtain ⟨p, rfl⟩ := AdjoinRoot.mk_surjective z
    rw [LinearMap.mem_range, LinearMap.mem_ker, hf, AdjoinRoot.mk_eq_zero, gcd_dvd_iff_exists]
    constructor
    · rintro ⟨y, hy⟩
      obtain ⟨q, rfl⟩ := AdjoinRoot.mk_surjective y
      change AdjoinRoot.mk P Q * AdjoinRoot.mk P q = AdjoinRoot.mk P p at hy
      rw [← map_mul, eq_comm, AdjoinRoot.mk_eq_mk] at hy
      obtain ⟨u, hu⟩ := hy
      exact ⟨u, q, sub_eq_iff_eq_add.mp hu⟩
    · rintro ⟨u, v, rfl⟩
      exact ⟨AdjoinRoot.mk P v, by simp [μ, map_mul, AdjoinRoot.mk_self]⟩
  have hsurj : Function.Surjective f := Ideal.Quotient.factor_surjective hle
  have := hP.finite_adjoinRoot
  have h₁ := μ.finrank_range_add_finrank_ker
  have h₂ := f.finrank_range_add_finrank_ker
  have hdeg : Module.finrank (ZMod 2) (AdjoinRoot G) = G.natDegree :=
    finrank_quotient_span_eq_natDegree
  rw [LinearMap.range_eq_top.mpr hsurj, finrank_top, ← he, hdeg] at h₂
  change Module.finrank (ZMod 2) μ.ker = G.natDegree
  omega

private theorem finrank_ker_path_eval (n : ℕ) (Q : (ZMod 2)[X]) :
    Module.finrank (ZMod 2) (aeval (pathOperator n) Q).ker =
      (gcd (fib (n + 1)) Q).natDegree := by
  let e := pathEquiv n
  let μ := LinearMap.mulLeft (ZMod 2) (AdjoinRoot.mk (fib (n + 1)) Q)
  have hk (z : AdjoinRoot (fib (n + 1))) : z ∈ μ.ker ↔ e z ∈ (aeval (pathOperator n) Q).ker := by
    simp only [LinearMap.mem_ker]
    change μ z = 0 ↔ aeval (pathOperator n) Q (pathModel n z) = 0
    rw [← pathModel_mul, ← map_zero (pathModel n)]
    exact e.injective.eq_iff.symm
  have he : μ.ker.map e.toLinearMap = (aeval (pathOperator n) Q).ker := by
    ext x
    constructor
    · rintro ⟨z, hz, rfl⟩
      exact (hk z).mp hz
    · intro hx
      obtain ⟨z, rfl⟩ := e.surjective x
      exact ⟨z, (hk z).mpr hx, rfl⟩
  exact (e.ofSubmodules _ _ he).finrank_eq.symm.trans
    (finrank_ker_quotient_mul _ _ (fib_succ_isMonicOfDegree n).monic)

/-- Sutner's rectangular-grid nullity formula over `ZMod 2`
(K. Sutner, "σ-Automata and Chebyshev-Polynomials", *Theoretical Computer Science*
230 (2000), 49–73, Theorem 5.1). -/
theorem nullityGrid_eq_fibonacci_gcd_degree (n m : ℕ) :
    nullityGrid n m = GridFibonacci.gcdDegree n m := by
  cases m with
  | zero =>
      rw [gcdDegree_zero_right]
      exact Module.finrank_zero_of_subsingleton
  | succ m =>
      rw [nullityGrid, ← (quietEquiv n m).finrank_eq]
      have hshift :
          aeval (pathOperator n) ((fib (m + 2)).comp (X + 1)) =
            fibAt (1 + pathOperator n) (m + 2) := by
        simp [aeval_comp, fibAt, add_comm]
      rw [← hshift, finrank_ker_path_eval]
      rfl

/-- Square-grid specialization of Sutner's formula. -/
theorem nullitySquare_eq_fibonacci_gcd_degree (n : ℕ) :
    nullitySquare n = GridFibonacci.gcdDegree n n :=
  nullityGrid_eq_fibonacci_gcd_degree n n
