import unittest

from ai_prototypes.finite_witness_search import _candidate_bases, _irreducibles, _rank, _rank_weights
from kernel_size import fibonacci_polynomial, fibonacci_rank
from polynomials import GF2Polynomial


def direct_nullity(base: int) -> int:
    poly = fibonacci_polynomial(base)
    return GF2Polynomial.gcd(poly, poly @ GF2Polynomial.from_number(0b11)).degree


class FiniteWitnessSearchTests(unittest.TestCase):
    def test_ranks_match_fibonacci_divisibility(self):
        y = GF2Polynomial.from_number(0b110)
        for degree, polys in _irreducibles(4):
            for q in polys:
                with self.subTest(degree=degree, q=q):
                    lifted = GF2Polynomial.from_number(q) @ y
                    self.assertEqual(_rank(q, degree), fibonacci_rank(lifted))

    def test_small_degree_census_matches_exact_small_boards(self):
        weights = _rank_weights(4, 10)
        for base in range(3, 500, 6):
            with self.subTest(base=base):
                exact = direct_nullity(base) // 4
                lower = sum(weight for rank, weight in weights.items() if base % rank == 0)
                self.assertLessEqual(lower, exact)
                if exact <= 4:
                    self.assertEqual(lower, exact)

    def test_compression_covers_every_small_witness(self):
        for target in (4, 8):
            degree = target // 4
            candidates = _candidate_bases(_rank_weights(degree, 10), degree)
            actual = [base for base in candidates if direct_nullity(base) == target]
            self.assertTrue(actual)
            for base in range(3, 3 * (2**target - 1) + 1, 6):
                if direct_nullity(base) == target:
                    self.assertTrue(any(base % smaller == 0 for smaller in actual), (target, base))
