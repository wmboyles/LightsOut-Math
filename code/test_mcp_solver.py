import unittest
from itertools import product
from unittest.mock import patch

from pulp import LpProblem, PULP_CBC_CMD
from pulp.constants import LpSolutionIntegerFeasible, LpStatusOptimal

from mcp_solver import _project_odd_span, solve_mcp_bounds
from mcp23_peak_certificate import verify_mcp23_peak_twelve_residues
from min_clicks import min_clicks_lp
from region_separator import label_counts
from verify_mcp_bounds import label_grid


class MostClicksSolverTests(unittest.TestCase):
    def test_projection_preserves_the_radius(self):
        counts = {0: 1, 1: 1, 2: 1, 3: 1, 4: 2, 7: 4}
        profile = _project_odd_span(counts)
        sizes = tuple(counts.values())
        brute = max(
            min(sum(m - x if (g & q).bit_count() % 2 else x
                    for g, m, x in zip(counts, sizes, presses))
                for q in range(8))
            for presses in product(*(range(m + 1) for m in sizes))
        )
        projected = max(int(profile.costs(presses).min())
                        for presses in product(*(range(m + 1) for m in profile.sizes)))
        self.assertEqual(profile.dimension, 2)
        self.assertEqual(profile.fixed, 4)
        self.assertEqual(projected, brute)

    def test_projection_reduces_the_23_by_23_model(self):
        d, counts = label_counts(23)
        profile = _project_odd_span(counts)
        self.assertLess(profile.dimension, d)
        self.assertLess(len(profile.labels), len(counts) - 1)

    def test_full_and_delayed_models_agree(self):
        full = min_clicks_lp(4)
        self.assertEqual(full.solve(PULP_CBC_CMD(msg=False)), LpStatusOptimal)
        result = solve_mcp_bounds(4, batch_size=1)
        self.assertGreater(result.rounds, 1)
        self.assertTrue(result.exact)
        self.assertEqual(result.lower, full.objective.value())
        self.assertEqual(result.lower, 7)

    def test_balanced_board_needs_no_solver(self):
        with patch.object(LpProblem, "solve", side_effect=AssertionError):
            self.assertEqual(solve_mcp_bounds(1).lower, 1)
            result = solve_mcp_bounds(5)
        self.assertTrue(result.exact)
        self.assertEqual(result.lower, 15)

    def test_seed_certificates_bound_both_target_boards_without_a_solve(self):
        for n, expected in ((19, (165, 172)), (23, (261, 263))):
            with self.subTest(n=n):
                result = solve_mcp_bounds(n, max_rounds=0)
                self.assertEqual((result.lower, result.upper), expected)

    def test_263_click_residue_character_is_in_the_core(self):
        verify_mcp23_peak_twelve_residues(label_grid(23)[1])

    def test_cbc_feasible_incumbent_is_not_an_optimality_certificate(self):
        profile = _project_odd_span(label_counts(4)[1])
        baseline = solve_mcp_bounds(4, max_rounds=0)
        limits = [range((m // 2 if g & (g - 1) == 0 else m) + 1)
                  for g, m in zip(profile.labels, profile.sizes)]
        radius = baseline.lower + 1
        axes = [0] + [1 << j for j in range(profile.dimension)]
        presses = next(p for p in product(*limits) if profile.costs(p)[axes].min() >= radius)

        def finish_early(problem, solver):
            problem.status = LpStatusOptimal
            problem.sol_status = LpSolutionIntegerFeasible
            variables = problem.variablesDict()
            for g, m in zip(profile.labels, presses):
                variables[f"p_{g}"].varValue = m
            variables["radius"].varValue = radius
            variables["even_slack"].varValue = (profile.fixed + sum(presses) - radius) // 2
            return LpStatusOptimal

        with patch.object(LpProblem, "solve", autospec=True, side_effect=finish_early):
            result = solve_mcp_bounds(4)
        self.assertEqual(result.rounds, 1)
        self.assertLessEqual(result.lower, 7)
        self.assertEqual(result.upper, 7)
        self.assertFalse(result.exact)
