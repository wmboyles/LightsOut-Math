"""Check the four-dimensional core projection for the 23-by-23 seed."""

from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, product

import numpy as np

from mcp19_peak_certificate import _span
from mcp19_quotient_certificate import _extend_basis
from region_separator import walsh_transform


CORE_BASIS = (10, 2720, 5189, 8834, 2, 32, 128, 512)
ODD_COSETS = (1, 3, 4, 5, 13, 14)
EVEN_COSETS = (2, 8, 10)
NORMALIZED = (0, 1, 2, 4)


def _characters(labels: tuple[int, ...]) -> np.ndarray:
    return np.array([[1 - 2*((g & y).bit_count() % 2) for y in range(16)]
                     for g in labels], dtype=np.int16)


@cache
def _core_profiles(cap: int) -> np.ndarray:
    """Keep the possible six odd-coset amplitudes on one four-variable slice."""
    ranges = [range(0 if i in NORMALIZED else -cap, cap + 1, 2) for i in range(6)]
    amplitudes = np.array(list(product(*ranges)), dtype=np.int16)
    scores = amplitudes @ _characters(ODD_COSETS)
    a, b, c = EVEN_COSETS
    assert a ^ b == c and a != b and a != 0 and b != 0
    groups = [[y for y in range(16)
               if ((y & a).bit_count() % 2, (y & b).bit_count() % 2) == phase]
              for phase in product(range(2), repeat=2)]
    room = cap - np.stack([scores[:, group].max(axis=1) for group in groups], axis=1)
    # The three even coefficients give a zero-mean score on these four fibers
    # with one residue modulo four. Round the ceilings down to that residue.
    possible = np.any([(room - (room - phase) % 4).sum(axis=1) >= 0
                       for phase in (0, 2)], axis=0)
    return amplitudes[possible]


def _residue_masks(amplitudes: np.ndarray) -> np.ndarray:
    return ((amplitudes // 2) % 2) @ (1 << np.arange(len(ODD_COSETS)))


def _residual_groups(
    counts: Counter[int], *, project: bool,
) -> tuple[dict[int, int], dict[int, list[int]]]:
    odd = [g for g, m in counts.items() if g and m % 2]
    span = _span(_extend_basis(list(CORE_BASIS) + odd, 14))
    assert all(span[g] < 8192 for g in odd)
    groups: dict[int, list[int]] = defaultdict(list)
    for g in counts:
        if (quotient := span[g] >> 8) and (not project or quotient < 32):
            groups[quotient].append(g)
    return span, groups


def _residual_data(
    grid: np.ndarray, counts: Counter[int], *, project: bool = False,
) -> tuple[dict[int, int], dict[int, int]]:
    span, groups = _residual_groups(counts, project=project)
    rows = set(map(int, grid[::2, 1::2].flat))
    cols = set(map(int, grid[1::2, ::2].flat))
    directions = {}
    slopes = {}
    for beta, group in groups.items():
        assert sum(counts[g] for g in group) % 2 == 0
        slopes[beta] = 0
        for g in group:
            if counts[g] % 2:
                slopes[beta] ^= span[g] & 255
        if len(group) != 4 or not all(counts[g] % 2 for g in group):
            continue
        a, b = [span[g] & 255 for g in group if g in rows]
        c, d = [span[g] & 255 for g in group if g in cols]
        assert not (set(group) & rows & cols)
        assert (a ^ b, c ^ d) == (4, 12)
        directions[beta] = (a ^ c) >> 4
    assert set(directions.values()) == {1, 4, 8}
    assert set(slopes.values()) == {0, 8}
    return directions, slopes


def _verify_core_phase_zero(directions: tuple[int, ...]) -> None:
    low, high = _core_profiles(4), _core_profiles(8)
    low_masks, high_masks = _residue_masks(low), _residue_masks(high)
    low_energy, high_energy = (np.sum(c**2, axis=1) for c in (low, high))
    for mask in range(1, 64):
        a, b = low_energy[low_masks == mask], high_energy[high_masks == mask]
        if len(a) and len(b):
            assert int(a.max()) + int(b.max()) < 192
    assert low_energy[low_masks == 0].max() == 48

    even = np.array(list(product(range(-8, 9, 2), repeat=3)), dtype=np.int16)
    even_scores = even[even.sum(axis=1) % 4 == 0] @ _characters(EVEN_COSETS)
    odd_scores = high[high_masks == 0] @ _characters(ODD_COSETS)
    energies = high_energy[high_masks == 0]
    limits: dict[int, int] = {}
    for score, energy in zip(odd_scores, energies, strict=True):
        candidates = even_scores + score
        for values in candidates[candidates.max(axis=1) <= 8]:
            peaks = list(map(int, np.flatnonzero(values == 8)))
            constant = sum(1 << i for i, beta in enumerate(directions)
                           if len({(beta & y).bit_count() % 2 for y in peaks}) <= 1)
            limits[constant] = max(limits.get(constant, 0), int(energy))

    full = (1 << len(directions)) - 1
    maximum = [max(v for mask, v in limits.items() if mask & required == required)
               for required in range(full + 1)]
    quadrant_limit = max(maximum[q] + maximum[full ^ q] for q in range(full + 1))
    assert quadrant_limit <= 240
    # The low half has eight points; each of the other two quadrants has four.
    assert 8*48 + 4*quadrant_limit < 16*96


def _subspaces(support: set[int]) -> set[frozenset[int]]:
    universe = support | {0}
    spaces = [frozenset({0})]
    seen = set(spaces)
    for space in spaces:
        for g in universe - space:
            new = space | frozenset(g ^ h for h in space)
            if new <= universe and new not in seen:
                seen.add(new)
                spaces.append(new)
    return seen


def _phase_zero_directions(grid: np.ndarray, counts: Counter[int]) -> None:
    quartets, slopes = _residual_data(grid, counts, project=True)
    spaces = _subspaces(set(slopes))
    change = frozenset(beta for beta, slope in slopes.items() if slope)
    for space in spaces:
        assert space ^ change not in spaces
        assert len({d for b, d in quartets.items() if b not in space}) >= 2
    for directions in ((1, 4), (1, 8), (4, 8)):
        _verify_core_phase_zero(directions)


@cache
def _phase_profiles(
    cap: int, residue: int, directions: tuple[int, ...],
) -> dict[tuple[int, int, int, int], set[tuple[int, ...]]]:
    """Absolute amplitudes by residue vector, mod-8 slope/phase and peak directions."""
    amplitudes = _core_profiles(cap)
    even = np.array(list(product(range(-cap, cap + 1, 2), repeat=3)), dtype=np.int16)
    even_scores = even @ _characters(EVEN_COSETS)
    offset_scores = [even_scores[even.sum(axis=1) % 4 == p] for p in range(4)]
    halves = _characters(directions) > 0
    phase_weights = 1 << np.arange(1, 16)
    phase_masks = {sum(1 << y for y in range(1, 16) if (y & h).bit_count() % 2): h
                   for h in range(16)}
    profiles: dict[tuple[int, int, int, int], set[tuple[int, ...]]] = defaultdict(set)
    for a, mask, score in zip(amplitudes, _residue_masks(amplitudes),
                           amplitudes @ _characters(ODD_COSETS), strict=True):
        total = score + offset_scores[(residue - int(score[0])) % 4]
        total = total[total.max(axis=1) <= cap]
        peak = total == cap
        constant = np.array([~peak[:, half].any(axis=1) | ~peak[:, ~half].any(axis=1)
                             for half in halves]).T @ (1 << np.arange(len(directions)))
        phases = ((total[:, 0] - residue) % 8) // 4
        slopes = (((total[:, 1:] - total[:, :1]) % 8) // 4) @ phase_weights
        sizes = tuple(map(int, np.abs(a)))
        for slope, phase, tag in set(zip(slopes, phases, constant, strict=True)):
            if slope not in phase_masks:
                continue
            h = phase_masks[slope]
            for required in range(1 << len(directions)):
                if tag & required == required:
                    # A sign-normalizing translation in y can change the intercept.
                    profiles[h, 0 if h else int(phase), int(mask), required].add(sizes)
    return profiles


def _amplitudes_fit(
    rows: list[set[tuple[int, ...]]], patterns: np.ndarray, residue: int,
) -> bool:
    options = []
    for i in range(6):
        fits = patterns[:, 0] % 4 == 2*(residue >> i & 1)
        for x, row in enumerate(rows):
            fits &= np.isin(patterns[:, x], list({v[i] for v in row}))
        options.append(patterns[fits])
    order = sorted(range(6), key=lambda i: len(options[i]))

    # Fix each full column in the order that offers the fewest choices first.
    def descend(depth: int, allowed: list[set[tuple[int, ...]]]) -> bool:
        if depth == len(order):
            return True
        i = order[depth]
        possible = [{r[i] for r in row} for row in allowed]
        for column in options[i]:
            if all(value in choices for value, choices in zip(column, possible, strict=True)):
                next_rows = [{r for r in row if r[i] == value}
                             for row, value in zip(allowed, column, strict=True)]
                if descend(depth + 1, next_rows):
                    return True
        return False

    return descend(0, rows)


@cache
def _verify_amplitude_quadrants(
    residue: int, low_cap: int, high_cap: int, directions: tuple[int, ...],
) -> None:
    low = _phase_profiles(low_cap, residue, directions)
    high = _phase_profiles(high_cap, residue, directions)
    truth = 1 - 2*((np.arange(65536, dtype=np.uint32)[:, None] >>
                    np.arange(16, dtype=np.uint32)) & 1).astype(np.int16)
    walsh_transform(truth)
    patterns = np.abs(truth)
    patterns = np.unique(patterns[patterns.max(axis=1) <= high_cap], axis=0)
    full = (1 << len(directions)) - 1

    def energy(values: set[tuple[int, ...]]) -> int:
        return max(sum(a*a for a in v) for v in values)

    for h in sorted({key[0] for key in low}):
        # Reindex x so the upper half contains the maxima and both halves split
        # into the two consecutive quadrants of the pair characters.
        phases = ((0, 0),) if h else product(range(16), range(2))
        for linear, shift in phases:
            for mask in range(64):
                for first in range(full + 1):
                    rows = []
                    for x in range(16):
                        phase = ((linear & x).bit_count() + shift) % 2
                        required = (0, 0, first, first ^ full)[x // 4]
                        table = low if x < 8 else high
                        row = table.get((h, phase, mask, required))
                        if not row:
                            break
                        rows.append(row)
                    if len(rows) == 16 and sum(map(energy, rows)) >= 16*96:
                        assert not _amplitudes_fit(rows, patterns, mask)


def _shared_residue_constraint(shared: frozenset[int], beta: int,
                               even_groups: dict[int, list[int]]) -> bool:
    """Return whether the common subgroup forces the original x-half."""
    single = sorted(g for g in shared if len(even_groups.get(g, ())) == 1)
    if any(a ^ b in single and even_groups[a][0] ^ even_groups[b][0] ^
           even_groups[a ^ b][0] == 8 for a, b in combinations(single, 2)):
        return True

    pairs = [(a, a ^ beta) for a in sorted(shared)
             if a < a ^ beta and a ^ beta in shared
             and 1 <= len(even_groups.get(a, ())) <= 2
             and 1 <= len(even_groups.get(a ^ beta, ())) <= 2]
    # The two triangles share beta. Its sign cancels when their sign products
    # are compared, leaving a slope independent of the two pair characters.
    assert any(all((a ^ b ^ c ^ d) < 16 and (a ^ b ^ c ^ d) & 3
                   for a, b, c, d in product(*(even_groups[g] for g in (*first, *second))))
               for first, second in combinations(pairs, 2))
    return False


def _verify_peak_twelve_split(grid: np.ndarray, counts: Counter[int]) -> None:
    span, groups = _residual_groups(counts, project=True)
    quartets, slopes = _residual_data(grid, counts, project=True)
    change = frozenset(g for g, slope in slopes.items() if slope)
    even = {g: [span[h] & 255 for h in labels] for g, labels in groups.items()
            if all(counts[h] % 2 == 0 for h in labels)}
    support = set(groups)
    for beta in range(1, 32):
        # Subtract the sole nonconstant quotient term in the split cap.
        # In core phase two, at least one unshifted quartet per direction remains.
        assert {d for g, d in quartets.items() if g != beta} == {1, 4, 8}
        spaces = {h for h in _subspaces(support | {beta}) if beta in support or beta in h}
        for space in spaces:
            required = tuple(sorted({d for g, d in quartets.items() if g != beta and g not in space}))
            if space ^ change in spaces:
                shared = (space & (space ^ change)) - {0, beta}
                if not _shared_residue_constraint(shared, beta, even):
                    # An independent half leaves two points in each pair quadrant,
                    # with the same cap-four/cap-eight energy bound as before.
                    assert len(required) >= 2
                    continue
            assert required
            if len(required) == 1:
                _verify_amplitude_quadrants(0, 4, 8, required)


def _verify_mod_eight(counts: Counter[int], coordinates: dict[int, int], dimension: int) -> None:
    for j in range(dimension):
        for i in range(j + 1):
            mask = (1 << i) | (1 << j)
            assert sum(counts[g] for g, c in coordinates.items() if c & mask == mask) % 2 == 0


def verify_mcp23_peak(grid: np.ndarray, *, transferable: bool) -> int:
    """Prove peak at least ten for odd tiles, and twelve for the original seed."""
    counts = Counter(map(int, grid.flat))
    core = set(map(int, grid[::2, ::2].flat)) - {0}
    span = _span(CORE_BASIS)
    assert len(span) == 256 and (span.keys() & counts.keys()) - {0} == core
    odd = {span[g] for g in core if counts[g] % 2}
    even = {span[g] for g in core if counts[g] % 2 == 0}
    assert odd == {(a << 4) | u for a in ODD_COSETS for u in range(16)}
    assert {g >> 4 for g in even} == set(EVEN_COSETS)
    assert len(_span(tuple(ODD_COSETS[i] for i in NORMALIZED))) == 16

    amplitudes = _core_profiles(6)
    residues = (amplitudes // 2) % 2
    masks = _residue_masks(amplitudes)
    weights = np.ones_like(residues)
    special = (masks == 13) | (masks == 50)
    weights[special] = 2 - residues[special]
    # At each fiber the weighted energy is below the lower bound for its mean.
    assert np.all(np.sum(weights * (amplitudes**2 - 16), axis=1) < 0)
    directions, _ = _residual_data(grid, counts)
    _verify_core_phase_zero(tuple(sorted(set(directions.values()))))
    if transferable:
        return 10
    assert all(counts[g] == 1 for g in span if counts[g] % 2 and g)
    # These overlap conditions make the core score mod 8 an affine character
    # plus a constant phase for every choice of signs and even coefficients.
    _verify_mod_eight(counts, span, 8)
    _phase_zero_directions(grid, counts)
    _verify_amplitude_quadrants(2, 6, 10, (1, 4, 8))
    return 12


def verify_mcp23_peak_twelve_residues(grid: np.ndarray) -> None:
    """Check that a 263-click board can only split residues within the core."""
    assert verify_mcp23_peak(grid, transferable=False) == 12
    counts = Counter(map(int, grid.flat))
    _verify_mod_eight(counts, {g: g for g in counts}, 14)
    _verify_peak_twelve_split(grid, counts)


def verify_mcp23_even_refit(counts: Counter[int], profile: np.ndarray) -> None:
    """Check that the recorded singleton signs cannot be improved by an even refit."""
    directions = (5567, 815, 16058, 1300, 1344)
    space = _span(directions)
    assert len(space) == 32
    assert all(any((g & d).bit_count() % 2 for d in directions)
               for g, size in counts.items() if g and size % 2 == 0)
    score = profile.copy()
    walsh_transform(score)
    assert all(score[1938 ^ x] == 16 for x in space)
