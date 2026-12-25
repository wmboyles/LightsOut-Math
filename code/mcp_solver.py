"""Compact PuLP models for the square-grid Most Clicks Problem."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from time import monotonic

import numpy as np
from pulp import LpMaximize, LpProblem, LpVariable, PULP_CBC_CMD, lpSum
from pulp.constants import (
    LpInteger,
    LpSolutionInfeasible,
    LpSolutionIntegerFeasible,
    LpSolutionOptimal,
    LpStatusInfeasible,
    LpStatusOptimal,
    LpStatusUnbounded,
)

from region_separator import label_counts, walsh_transform
from verify_mcp_bounds import SEED_BOUNDS, verify_seed


@dataclass(frozen=True)
class MCPBounds:
    lower: int
    upper: int
    rounds: int
    quiet_constraints: int

    @property
    def exact(self) -> bool:
        return self.lower == self.upper


@dataclass(frozen=True)
class _Profile:
    dimension: int
    fixed: int
    labels: tuple[int, ...]
    sizes: tuple[int, ...]
    source_labels: tuple[int, ...]

    @property
    def upper(self) -> int:
        active = sum(self.sizes)
        # A nonzero odd coefficient makes the score nonconstant.
        return self.fixed + active // 2 - int(self.dimension > 0 and active % 2 == 0)

    def costs(self, presses: tuple[int, ...]) -> np.ndarray:
        coefficients = np.zeros(1 << self.dimension, dtype=np.int64)
        coefficients[list(self.labels)] = [m - 2*x for m, x in zip(self.sizes, presses)]
        walsh_transform(coefficients)
        return self.fixed + (sum(self.sizes) - coefficients) // 2

    def normalize(self, presses: tuple[int, ...]) -> tuple[int, ...]:
        phase = sum(g for g, m, x in zip(self.labels, self.sizes, presses)
                    if g & (g - 1) == 0 and 2*x > m)
        return tuple(m - x if (g & phase).bit_count() % 2 else x
                     for g, m, x in zip(self.labels, self.sizes, presses))


def _project_odd_span(counts: dict[int, int]) -> _Profile:
    pivots: dict[int, tuple[int, int]] = {}

    def coordinates(label: int) -> tuple[int, int]:
        coords = 0
        while label and label.bit_length() in pivots:
            row, part = pivots[label.bit_length()]
            label ^= row
            coords ^= part
        return label, coords

    for label, size in sorted(counts.items()):
        if label and size % 2:
            row, coords = coordinates(label)
            if row:
                pivots[row.bit_length()] = row, coords ^ (1 << len(pivots))

    # Averaging over the annihilator of the odd span erases precisely the
    # discarded coefficients. Their classes are even and can be balanced.
    fixed = counts.get(0, 0)
    kept = []
    for label, size in counts.items():
        if label:
            row, coords = coordinates(label)
            if row:
                fixed += size // 2
            else:
                kept.append((coords, size, label))
    kept.sort()
    return _Profile(len(pivots), fixed, tuple(g for g, _, _ in kept),
                    tuple(m for _, m, _ in kept), tuple(g for _, _, g in kept))


class _Problem:
    def __init__(self, profile: _Profile):
        self.problem = LpProblem("Most_Clicks", LpMaximize)
        self.radius = LpVariable("radius", profile.fixed, profile.upper, cat=LpInteger)
        # A quiet translation can make the imbalances of the odd basis labels
        # simultaneously positive. These labels are the unit coordinates.
        self.presses = tuple(
            LpVariable(f"p_{g}", 0, m // 2 if g & (g - 1) == 0 else m, cat=LpInteger)
            for g, m in zip(profile.labels, profile.sizes)
        )
        self.profile = profile
        self.problem += self.radius
        if profile.dimension:
            # Every quiet pattern has even weight, so all costs have one parity.
            slack = LpVariable("even_slack", lowBound=0, cat=LpInteger)
            self.problem += profile.fixed + lpSum(self.presses) - self.radius == 2*slack
        self.added = {0}

    def add_quiet_constraints(self, moves: Iterable[int]) -> None:
        for move in moves:
            if move in self.added:
                continue
            constant = self.profile.fixed
            terms = []
            for g, m, x in zip(self.profile.labels, self.profile.sizes, self.presses):
                if (g & move).bit_count() % 2:
                    constant += m
                    terms.append(-x)
                else:
                    terms.append(x)
            self.problem += self.radius <= constant + lpSum(terms)
            self.added.add(move)


def full_mcp_lp(n: int) -> LpProblem:
    """Build the full projected ILP; use solve_mcp_bounds for larger grids."""
    model = _Problem(_project_odd_span(label_counts(n)[1]))
    model.add_quiet_constraints(range(1, 1 << model.profile.dimension))
    return model.problem


def _integer_value(variable: LpVariable) -> int:
    value = variable.value()
    if value is None or abs(value - round(value)) > 1e-5:
        raise RuntimeError(f"No integer incumbent for {variable.name}.")
    answer = round(value)
    if answer < variable.lowBound or (
        variable.upBound is not None and answer > variable.upBound
    ):
        raise RuntimeError(f"Incumbent violates the bounds for {variable.name}.")
    return answer


def solve_mcp_bounds(
    n: int, *, time_limit: float | None = None, max_rounds: int | None = None,
    batch_size: int = 128, max_rank: int = 22, msg: bool = False,
) -> MCPBounds:
    """Solve sparse relaxations and check each incumbent against every quiet move.

    A time- or round-limited run returns proven endpoints, not an unchecked
    incumbent as an exact MCP value. Recorded seed certificates are checked
    and used when available. max_rank bounds the Walsh array size.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    if max_rounds is not None and max_rounds < 0:
        raise ValueError("max_rounds must be nonnegative.")
    if time_limit is not None and (not isfinite(time_limit) or time_limit < 0):
        raise ValueError("time_limit must be finite and nonnegative.")
    if max_rank < 0:
        raise ValueError("max_rank must be nonnegative.")
    deadline = None if time_limit is None else monotonic() + time_limit
    certificate = SEED_BOUNDS.get(n)
    seed = (verify_seed(n, certificate)
            if __debug__ and certificate is not None and certificate.dimension <= max_rank else None)
    counts = label_counts(n)[1] if seed is None else seed[0]
    profile = _project_odd_span(counts)
    if profile.dimension > max_rank:
        raise ValueError(f"Projected rank {profile.dimension} exceeds max_rank={max_rank}.")
    positive = tuple(m // 2 for m in profile.sizes)
    # Normalize the all-negative odd witness by flipping the odd basis labels.
    negative = tuple(m // 2 + (m % 2 and g.bit_count() % 2 == 0)
                     for g, m in zip(profile.labels, profile.sizes))
    lower = max(int(profile.costs(presses).min()) for presses in (positive, negative))
    upper = profile.upper
    if seed is not None:
        _, witness, peak_lower, _ = seed
        presses = tuple((m - int(witness[g])) // 2
                        for g, m in zip(profile.source_labels, profile.sizes))
        lower = max(lower, int(profile.costs(profile.normalize(presses)).min()))
        upper = min(upper, (n*n + counts[0] - peak_lower) // 2)
    if lower > upper:
        raise RuntimeError("The verified MCP lower and upper bounds are inconsistent.")
    rounds = 0
    if lower == upper or max_rounds == 0:
        return MCPBounds(lower, upper, rounds, 0)

    model = _Problem(profile)
    model.add_quiet_constraints(1 << j for j in range(profile.dimension))
    while lower < upper and (max_rounds is None or rounds < max_rounds):
        remaining = None if deadline is None else deadline - monotonic()
        if remaining is not None and remaining <= 0:
            break
        model.radius.lowBound = lower + 1
        model.radius.upBound = upper
        model.problem.solve(PULP_CBC_CMD(msg=msg, timeLimit=remaining))
        rounds += 1
        status = model.problem.status
        solution_status = model.problem.sol_status
        if status == LpStatusInfeasible and solution_status == LpSolutionInfeasible:
            upper = lower
            break
        if status == LpStatusUnbounded:
            raise RuntimeError("The MCP relaxation was unexpectedly unbounded.")
        if solution_status not in (LpSolutionIntegerFeasible, LpSolutionOptimal):
            break
        radius = _integer_value(model.radius)
        costs = profile.costs(tuple(_integer_value(x) for x in model.presses))
        if any(costs[move] < radius for move in model.added):
            raise RuntimeError("The incumbent violates an installed quiet constraint.")
        lower = max(lower, int(costs.min()))
        if status != LpStatusOptimal or solution_status != LpSolutionOptimal:
            break
        if lower > radius:
            raise RuntimeError("The reported optimum is below a verified press-set cost.")
        upper = radius
        if lower == upper:
            break

        violated = np.flatnonzero(costs < radius)
        if violated.size > batch_size:
            worst = np.argpartition(costs[violated], batch_size-1)[:batch_size]
            violated = violated[worst]
        model.add_quiet_constraints(map(int, violated))

    return MCPBounds(lower, upper, rounds, len(model.added) - 1)
