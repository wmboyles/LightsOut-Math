import LightsOut.ExternalResults.FibonacciDoubling
import LightsOut.ExternalResults.FibonacciLaurent
import LightsOut.ExternalResults.RankExistence
import LightsOut.ExternalResults.Squarefree
import LightsOut.ExternalResults.StrongDivisibility
import LightsOut.ExternalResults.Sutner

/-! Fibonacci-polynomial results for Lights Out grids. This module re-exports
the cited Fibonacci results and combines strong divisibility and Sutner's formula
to derive tiling bounds. -/

open GridFibonacci

/-- Tiling rows and columns independently cannot decrease the polynomial
gcd-degree prediction. -/
theorem GridFibonacci.gcdDegree_le_tiled (n m k l : ℕ) (hk : 0 < k) (hl : 0 < l) :
    gcdDegree n m ≤ gcdDegree (tiledSize n k) (tiledSize m l) := by
  have hsize (a b : ℕ) (hb : 0 < b) :
      tiledSize a b + 1 = (a + 1) * b := by
    unfold tiledSize
    rw [add_mul]
    omega
  apply gcdDegree_mono_of_dvd
  · rw [hsize n k hk]
    exact ⟨k, by ring⟩
  · rw [hsize m l hl]
    exact ⟨l, by ring⟩

/-- Polynomial proof of the rectangular grid-tiling nullity bound. -/
theorem nullityGrid_le_tiled_via_fibonacci (n m k l : ℕ)
    (hk : 0 < k) (hl : 0 < l) :
    nullityGrid n m ≤ nullityGrid (tiledSize n k) (tiledSize m l) := by
  rw [nullityGrid_eq_fibonacci_gcd_degree,
    nullityGrid_eq_fibonacci_gcd_degree]
  exact GridFibonacci.gcdDegree_le_tiled n m k l hk hl

/-- Square-grid specialization of the polynomial tiling argument. -/
theorem nullitySquare_le_tiled_via_fibonacci (n k : ℕ) (hk : 0 < k) :
    nullitySquare n ≤ nullitySquare (tiledSize n k) := by
  change nullityGrid n n ≤ nullityGrid (tiledSize n k) (tiledSize n k)
  exact nullityGrid_le_tiled_via_fibonacci n n k k hk hk

private theorem tiledSize_pred_mul (n k : ℕ) (hn : 0 < n) :
    tiledSize (n - 1) k = n * k - 1 := by
  have h : n - 1 + 1 = n := by omega
  calc
    tiledSize (n - 1) k = ((n - 1) + 1) * k - 1 := by
      simp [tiledSize, add_mul]
    _ = n * k - 1 := by rw [h]

/-- The paper's `nk - 1` inequality, generalized to independently tiled
rectangular dimensions. -/
theorem nullityGrid_mul_sub_one_ge_via_fibonacci
    (n m k l : ℕ) (hn : 0 < n) (hm : 0 < m)
    (hk : 0 < k) (hl : 0 < l) :
    nullityGrid (n - 1) (m - 1) ≤ nullityGrid (n * k - 1) (m * l - 1) :=
  (nullityGrid_le_tiled_via_fibonacci (n - 1) (m - 1) k l hk hl).trans_eq
    (congrArg₂ nullityGrid (tiledSize_pred_mul n k hn) (tiledSize_pred_mul m l hm))

/-- Square-grid form `d(nk - 1) ≥ d(n - 1)` from the polynomial argument. -/
theorem nullitySquare_mul_sub_one_ge_via_fibonacci
    (n k : ℕ) (hn : 0 < n) (hk : 0 < k) :
    nullitySquare (n - 1) ≤ nullitySquare (n * k - 1) := by
  change nullityGrid (n - 1) (n - 1) ≤ nullityGrid (n * k - 1) (n * k - 1)
  exact nullityGrid_mul_sub_one_ge_via_fibonacci n n k k hn hn hk hk
