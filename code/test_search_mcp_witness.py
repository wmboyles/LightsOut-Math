import unittest

import numpy as np

from mcp23_peak_certificate import verify_mcp23_even_refit
from search_mcp_witness import _fitness, _pair_fitness, _scores
from verify_mcp_bounds import SEED_BOUNDS, verify_seed


class WitnessMutationTests(unittest.TestCase):
    def test_23_witness_cannot_be_improved_by_changing_even_counts(self):
        counts, profile, _, _ = verify_seed(23, SEED_BOUNDS[23], transferable=True)
        verify_mcp23_even_refit(counts, profile)

    def test_pair_fitness_ranks_mutations_by_exact_cost(self):
        labels = np.array([1, 2, 3, 5], dtype=np.int32)
        profile = np.array([1, -1, 2, 0])
        indices = np.array([0, 1, 2, 3, 3])
        signs = np.array([-1, 1, -1, -1, 1])
        target = 0
        scores = _scores(profile, labels, 8)
        rank = _pair_fitness(scores, labels[indices], signs, target)
        offsets = set()
        for i, g in enumerate(indices):
            for j, h in enumerate(indices):
                if g == h:
                    self.assertEqual(rank[i, j], np.iinfo(np.int64).max)
                    continue
                changed = profile.copy()
                changed[g] += 2 * signs[i]
                changed[h] += 2 * signs[j]
                exact = _fitness(_scores(changed, labels, 8), target).sum()
                offsets.add(4 * int(exact) - int(rank[i, j]))
        self.assertEqual(len(offsets), 1)
