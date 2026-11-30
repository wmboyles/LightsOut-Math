import LightsOut.Grid

/-! External computational certificates for the two known Wieferich primes. -/

namespace LightsOutNumberTheory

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

end LightsOutNumberTheory
