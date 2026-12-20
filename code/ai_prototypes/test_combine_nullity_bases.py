import unittest

from sympy import n_order

from ai_prototypes.combine_nullity_bases import Witness, combine, search_pairs
from kernel_size import grid_nullity


def witness(base: int) -> Witness:
    return Witness(base, int(n_order(2, base)), grid_nullity(base - 1))


class CombineNullityBasesTests(unittest.TestCase):
    def test_exact_addition_over_the_four_element_field(self):
        hit = combine(witness(33), witness(129), {3: 0})
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit.result.base, 1419)
        self.assertEqual(hit.result.nullity, grid_nullity(1418))

    def test_pair_search_subtracts_the_common_base(self):
        hits = search_pairs([witness(165), witness(195)], set(range(1, 100)), {15: 4})
        self.assertEqual(len(hits), 1)
        hit = next(iter(hits.values()))
        self.assertEqual(hit.common, 15)
        self.assertEqual(hit.result.base, 2145)
        self.assertEqual(hit.result.nullity, grid_nullity(2144))

    def test_mismatched_common_field_parts_are_not_added(self):
        self.assertIsNone(combine(witness(7), witness(15), {1: 0, 3: 0}))
