"""Check the four residual lower bounds from the 19-by-19 parity blocks."""

from collections import Counter
from itertools import combinations, product
from pathlib import Path

import numpy as np

from mcp19_peak_certificate import _insert, _span, _xor_indices


SLICES = (
    ((1, 12, 56, 230), (1, 12, 59, 229), (1, 12, 100, 183)),
    ((1, 24, 250, 183), (1, 96, 119, 207), (1, 148, 119, 59),
     (1, 224, 88, 78), (1, 250, 67, 236)),
    ((2, 32, 12, 72), (2, 32, 20, 80), (2, 148, 252, 186), (2, 175, 235, 197)),
    ((10, 148, 49, 105), (21, 176, 232, 26), (23, 130, 49, 83),
     (47, 25, 238, 107), (94, 81, 152, 172), (150, 176, 19, 210),
     (174, 127, 152, 234), (208, 25, 45, 78), (94, 161, 104, 203)),
)


def _extend_basis(labels: list[int], dimension: int) -> tuple[int, ...]:
    basis: list[int] = []
    rows: dict[int, int] = {}
    for g in (*labels, *(1 << i for i in range(dimension))):
        rank = len(rows)
        _insert(rows, g)
        if len(rows) != rank:
            basis.append(g)
    assert len(basis) == dimension
    return tuple(basis)


def _slice_equations(
    counts: Counter[int], slices: list[tuple[int, ...]],
) -> list[tuple[bytes, list[tuple[int, int]]]]:
    bit = {g: 2 << i for i, g in enumerate(sorted(counts))}
    output = []
    for basis in slices:
        assert len(basis) == 4 and len(set(basis)) == 4
        span = _span(_extend_basis(list(basis), 8))
        groups: list[list[int]] = [[] for _ in range(16)]
        for g in bit:
            groups[span[g] >> 4].append(g)
        extra = set(groups[0]) - set(basis)
        assert set(basis) <= set(groups[0]) and all(counts[g] % 2 for g in basis)
        assert len(extra) <= 1 and all(counts[g] % 2 == 0 for g in extra)

        flips = []
        parity_bit = 0
        if extra:
            g, = extra
            flips = [1 << j for j in range(4) if span[g] >> j & 1]
            assert len(flips) >= 2
            parity_bit = bit[g] ^ (counts[g] // 2 % 2)

        equations = []
        for beta, group in enumerate(groups[1:], 1):
            total = sum(counts[g] for g in group)
            assert total % 2 == 0
            slope = 0
            for g in group:
                if counts[g] % 2:
                    slope ^= span[g] & 15
            form = sum(bit[g] for g in group) ^ (total // 2 % 2)
            form ^= _xor_indices(slope, [bit[g] for g in basis])
            # A balanced extra label saturates at zero; otherwise each listed flip saturates.
            changes = {bool(slope & q) for q in flips}
            if changes == {True}:
                form ^= parity_bit
            elif len(changes) == 2:
                equations.append((0, parity_bit))
            equations.append((beta, form))
        output.append((bytes(span[g] >> 4 for g in range(256)), equations))
    return output


def _contradicts_peak_four(
    slices: list[tuple[bytes, list[tuple[int, int]]]],
    triangle: tuple[int, int, int] | None = None,
) -> bool:
    rows: dict[int, int] = {}
    for coordinates, equations in slices:
        changed = 0
        if triangle:
            quotient = {coordinates[g] for g in triangle}
            if 0 in quotient:
                continue
            assert len(quotient) == 3
            changed = sum(1 << beta for beta in quotient)
        for beta, form in equations:
            _insert(rows, form ^ (changed >> beta & 1))
            if rows.get(1) == 1:
                return True
    return False


def _check_phase_six(
    counts: Counter[int], annihilators: list[tuple[int, ...]], slices: list[tuple[int, ...]],
) -> None:
    quartets = [sum(1 << i for i in axes) for axes in combinations(range(8), 4)]
    rows: dict[int, int] = {}
    for dual in annihilators:
        assert len(dual) == 4 and len(_span(dual)) == 16
        odd = [g for g, m in counts.items() if m % 2
               and all((g & d).bit_count() % 2 == 0 for d in dual)]
        assert len(odd) == 4 and len(_span(tuple(odd))) == 16
        _insert(rows, sum(1 << i for i, mask in enumerate(quartets)
                          if len(_span_independent([x & mask for x in dual])) == 4))
    assert len(rows) == len(quartets)

    equations = _slice_equations(counts, slices)
    for a, b in combinations(range(1, 256), 2):
        if (c := a ^ b) > b:
            assert _contradicts_peak_four(equations, (a, b, c)), (a, b, c)


def _span_independent(basis: list[int]) -> dict[int, int]:
    rows: dict[int, int] = {}
    for g in basis:
        _insert(rows, g)
    return rows


def verify_mcp19_quotient_bounds(grid: np.ndarray) -> None:
    counts = Counter(map(int, grid.flat))
    path = Path(__file__).with_name("serialization") / "mcp19_quotient_phase6.txt"
    data: dict[tuple[int, str], list[tuple[int, ...]]] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        block, kind, *labels = line.split()
        assert int(block) in range(4) and kind in ("P", "R")
        assert len(labels) == 4
        basis = tuple(int(g, 16) for g in labels)
        assert all(0 < g < 256 for g in basis)
        data.setdefault((int(block), kind), []).append(basis)
    for block, ((i, j), slices) in enumerate(zip(product(range(2), repeat=2), SLICES, strict=True)):
        labels = sorted(set(map(int, grid[i::2, j::2].flat)) - {0})
        basis = _extend_basis(labels, 16)
        span = _span(basis)
        assert all(span[g] < 256 for g in labels)
        assert all(g in labels for g in basis[:8]) and basis[8] not in labels
        quotient: Counter[int] = Counter()
        for g, m in counts.items():
            if a := span[g] >> 8:
                quotient[a] += m
        assert sum(quotient.values()) % 2 == 0
        for degree in (1, 2, 3):
            for axes in combinations(range(8), degree):
                mask = sum(1 << axis for axis in axes)
                assert sum(m for g, m in quotient.items() if g & mask == mask) % 2 == 0
        assert _contradicts_peak_four(_slice_equations(quotient, list(slices))), (i, j)
        _check_phase_six(quotient, data[block, "P"], data[block, "R"])

        odd = [span[g] for g, m in counts.items() if g and m % 2]
        pairs = [(1 << u) | (1 << v) for u, v in combinations(range(8, 16), 2)]
        mixed_cubics = [
            sum(1 << k for k, pair in enumerate(pairs)
                if sum(g & (pair | (1 << y)) == (pair | (1 << y)) for g in odd) % 2)
            for y in range(8)
        ]
        assert len(_span_independent(mixed_cubics)) == 7
        kernel, = [x for x in range(1, 256) if not _xor_indices(x, mixed_cubics)]
        flips = [g for g in labels if (span[g] & kernel).bit_count() % 2]
        assert len(flips) == 32 and all(counts[g] == 1 for g in flips)
