"""Replay the period-20 slice and 19-by-19 projection certificates."""

from collections import Counter
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import numpy as np

from region_separator import walsh_transform

PROJECTION_BASIS = (7168, 10912, 16645, 17413, 17493, 20752, 23223,
                    32928, 33448, 44032, 49600, 5, 108)


def _insert(rows: dict[int, int], row: int) -> None:
    while row.bit_length() in rows:
        row ^= rows[row.bit_length()]
    if row:
        rows[row.bit_length()] = row


def _xor_indices(mask: int, values: list[int]) -> int:
    value = 0
    while mask:
        bit = mask & -mask
        value ^= values[bit.bit_length() - 1]
        mask ^= bit
    return value


def _forms(rows: dict[int, int], size: int) -> tuple[list[int], int]:
    forms: list[int] = []
    free = 0
    for i in range(size):
        if i + 1 in rows:
            forms.append(_xor_indices(rows[i + 1] ^ (1 << i), forms))
        else:
            forms.append(1 << free)
            free += 1
    return forms, free


def _span(basis: tuple[int, ...]) -> dict[int, int]:
    coordinates = {0: 0}
    for j, g in enumerate(basis):
        assert g not in coordinates
        coordinates.update({h ^ g: a | (1 << j) for h, a in coordinates.items()})
    return coordinates


def _has_odd_quotient(basis: tuple[int, ...], odd: list[int]) -> bool:
    rows: dict[int, int] = {}
    for g in basis:
        _insert(rows, g)
    pivots = sorted(rows.items(), reverse=True)
    buckets: Counter[int] = Counter()
    for g in odd:
        for i, row in pivots:
            if g >> (i - 1) & 1:
                g ^= row
        buckets[g] += 1
    return any(g and n % 2 for g, n in buckets.items())


def verify_mcp19_peak_certificate(grid: np.ndarray) -> None:
    counts = Counter(map(int, grid.flat))
    odd = sorted(g for g in counts if g and counts[g] % 2)
    even = {g for g in counts if g and counts[g] % 2 == 0}
    assert len(odd) == 232 and len(even) == 62
    index = {g: 1 << i for i, g in enumerate(odd)}
    path = Path(__file__).with_name("serialization") / "mcp19_peak16.txt"

    covered: set[int] = set()
    phases: dict[int, list[tuple[int, ...]]] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        kind, *labels = line.split()
        basis = tuple(int(g, 16) for g in labels)
        assert len(basis) == 12 and set(basis) <= index.keys()
        coordinates = _span(basis)
        extra = (coordinates.keys() & counts.keys()) - set(basis) - {0}
        assert _has_odd_quotient(basis, odd)
        if kind == "C":
            assert not extra
            covered.update(basis)
        else:
            assert kind == "N" and len(extra) == 1
            e, = extra
            assert e in even
            phases.setdefault(e, []).append(tuple(g for i, g in enumerate(basis)
                                                   if coordinates[e] >> i & 1))
    assert covered == index.keys()

    normalization = []
    rank: dict[int, int] = {}
    for g in odd:
        size = len(rank)
        _insert(rank, g)
        if len(rank) != size:
            normalization.append(g)
    assert len(rank) == 16
    coordinates = _span(tuple(normalization))
    equations: dict[int, dict[int, int]] = {}
    for reflected in (grid, grid.T):
        for k in range(4):
            rotated = np.rot90(reflected, k)
            rotated_labels = dict(zip(map(int, grid.flat), map(int, rotated.flat), strict=True))
            images = [rotated_labels[b] for b in normalization]
            image = {g: _xor_indices(coordinates[g], images) for g in counts}
            assert all(image[int(g)] == h for g, h in zip(grid.flat, rotated.flat, strict=True))
            for e, representatives in phases.items():
                target = image[e]
                assert target in even
                rows = equations.setdefault(target, {index[g].bit_length(): index[g]
                                                      for g in normalization})
                base, *others = [sum(index[image[g]] for g in phase)
                                 for phase in representatives]
                for phase in others:
                    _insert(rows, phase ^ base)
    assert equations.keys() == even

    def excludes(rows: dict[int, int]) -> bool:
        forms, _ = _forms(rows, len(odd))
        return 2*forms.count(0) - len(odd) - 2*len(even) > 14

    def merge(first: dict[int, int], second: dict[int, int]) -> dict[int, int]:
        rows = first.copy()
        for row in second.values():
            _insert(rows, row)
        return rows

    remaining = sorted(e for e, rows in equations.items() if not excludes(rows))
    pairs = {}
    neighbors = {e: set() for e in remaining}
    for e, f in combinations(remaining, 2):
        rows = merge(equations[e], equations[f])
        if not excludes(rows):
            pairs[e, f] = rows
            neighbors[e].add(f)
            neighbors[f].add(e)

    for e, f, g in combinations(remaining, 3):
        if f not in neighbors[e] or g not in neighbors[e] & neighbors[f]:
            continue
        rows = merge(pairs[e, f], equations[g])
        if excludes(rows):
            continue
        forms, free = _forms(rows, len(odd))
        assert free <= 2
        possible_support = {e, f, g} | (neighbors[e] & neighbors[f] & neighbors[g])
        for profile in range(1 << free):
            score = np.zeros(1 << 16, dtype=np.int16)
            score[odd] = [1 - 2*((profile & a).bit_count() % 2) for a in forms]
            walsh_transform(score)
            assert score.max() > 14 + 2*len(possible_support)


def _mcp19_projection(counts: Counter[int]) -> list[int]:
    basis = PROJECTION_BASIS
    span = _span(basis)
    labels = sorted((span.keys() & counts.keys()) - {0})
    assert len(labels) == 39 and all(counts[g] == 1 for g in labels)
    free = [span[g] for g in labels if g not in basis]
    assert len(free) == 26 and set(basis) <= set(labels)
    return free


def _projected_profiles(free: list[int], needed_at_origin: int | np.ndarray) -> Iterator[int]:
    cuts: dict[int, int] = {}
    for s in range(1 << 13):
        limit = needed_at_origin if isinstance(needed_at_origin, int) else int(needed_at_origin[s])
        needed = limit - s.bit_count()
        if needed > 0:
            mask = sum(((s & a).bit_count() % 2) << j for j, a in enumerate(free))
            cuts[mask] = max(cuts.get(mask, 0), needed)
    ordered = sorted(cuts.items(), key=lambda p: (-p[1], p[0]))
    size = 1 << (len(free) // 2)
    assignments = np.arange(size, dtype=np.int16)
    popcount = np.fromiter((i.bit_count() for i in range(size)), dtype=np.int8)
    full = (1 << size) - 1
    sieve = []
    for mask, needed in ordered[:480]:
        low, high = mask % size, mask // size
        distances = popcount[assignments ^ high]
        allowed = [full] + [int.from_bytes(
            np.packbits(distances >= n, bitorder="little").tobytes(), "little"
        ) for n in range(1, needed + 1)]
        sieve.append((low, needed, allowed))
    for low in range(size):
        survivors = full
        for expected, needed, allowed in sieve:
            survivors &= allowed[max(0, needed - (low ^ expected).bit_count())]
            if not survivors:
                break
        while survivors:
            bit = survivors & -survivors
            x = low + (bit.bit_length() - 1)*size
            if all((x ^ mask).bit_count() >= needed for mask, needed in ordered):
                yield x
            survivors ^= bit


def verify_mcp19_peak18_certificate(counts: Counter[int]) -> None:
    # A peak at most 16 needs at least 12 negative terms at each character.
    assert next(_projected_profiles(_mcp19_projection(counts), 12), None) is None


def verify_mcp19_projection_phases(counts: Counter[int]) -> None:
    free = _mcp19_projection(counts)
    points = np.arange(1 << 13, dtype=np.uint32)
    popcount = np.fromiter((i.bit_count() for i in range(len(points))), dtype=np.int8)
    masks = np.zeros_like(points)
    for j, g in enumerate(free):
        masks |= (popcount[points & g].astype(np.uint32) & 1) << j
    for profile in _projected_profiles(free, 11):
        pattern = masks ^ profile
        weight = popcount[pattern & (len(points) - 1)] + popcount[pattern >> 13] + popcount
        assert weight.min() == 11
        affine: dict[int, int] = {}
        for s in points[weight <= 12]:
            _insert(affine, (1 << 13) | int(s))
            if len(affine) == 14:
                break
        assert len(affine) == 14
