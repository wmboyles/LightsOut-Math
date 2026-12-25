"""Verify that the 39-label projection cannot extend to Walsh peak 18."""

import subprocess
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from mcp19_peak_certificate import (
    PROJECTION_BASIS, _mcp19_projection, _projected_profiles, _span, _xor_indices,
)


def _projection_data(
    counts: Counter[int], beta: int, split: tuple[int, int] | None,
) -> tuple[list[int], list[int], list[int], np.ndarray, np.ndarray, np.ndarray]:
    free = _mcp19_projection(counts)
    basis = list(PROJECTION_BASIS)
    span = _span(tuple(basis))
    for j in range(16):
        g = 1 << j
        if g not in span:
            bit = 1 << len(basis)
            span.update({h ^ g: a | bit for h, a in span.items()})
            basis.append(g)
    assert len(basis) == 16
    odd = [span[g] for g in counts if g and counts[g] % 2]

    def cubic(*indices: int) -> int:
        mask = sum(1 << j for j in indices)
        return sum(a & mask == mask for a in odd) % 2

    points = np.arange(1 << 13, dtype=np.uint32)
    low_mask = len(points) - 1
    popcount = np.fromiter((i.bit_count() for i in range(len(points))), dtype=np.int8)
    if split is None:
        caps = np.full(len(points), 18, dtype=np.int8)
    else:
        h, phase = split
        assert 0 < span[h] < len(points)
        caps = np.where((popcount[points & span[h]] & 1) == phase, 20, 16).astype(np.int8)
    phases = [
        sum(cubic(i, j, k) << i for i in range(13))
        for j, k in ((14, 15), (13, 15), (13, 14))
    ]
    lam = _xor_indices(beta, phases)
    linear = [popcount[points & a] & 1 for a in phases]
    residuals = np.zeros(len(points), dtype=np.int8)
    for i in range(3):
        j, k = (j for j in range(3) if j != i)
        defect = linear[j] & linear[k]
        for a, b in combinations(range(13), 2):
            if cubic(a, b, 13 + i):
                mask = (1 << a) | (1 << b)
                defect ^= (points & mask) == mask
        residuals |= defect << i

    def passes(points: np.ndarray) -> bool:
        rows = {}
        for y in points:
            a, rhs = int(y) | len(popcount), int(residuals[y])
            while a.bit_length() in rows:
                row, value = rows[a.bit_length()]
                a ^= row
                rhs ^= value
            if a:
                rows[a.bit_length()] = a, rhs
            elif rhs:
                return False
        return True

    masks = np.zeros_like(points)
    for j, g in enumerate(free):
        masks |= (popcount[points & g].astype(np.uint32) & 1) << j
    profiles = []
    for profile in _projected_profiles(free, (40 - caps)//2):
        pattern = masks ^ profile
        weights = popcount[pattern & low_mask] + popcount[pattern >> 13] + popcount
        slack = caps - (39 - 2*weights)
        assert slack.min() == 1
        if split is not None or passes(np.flatnonzero(slack == 1)):
            profiles.append(profile)
    if split is None:
        assert len(profiles) == 10842

    block = [((a & low_mask) ^ lam, m) for g, m in counts.items()
             if (a := span[g]) >> 13 == beta]
    singleton = sorted(a for a, m in block if m == 1)
    double = sorted(a for a, m in block if m == 2)
    assert (len(singleton), len(double), len(block)) == ((19, 8, 27) if beta == 7 else (19, 9, 28))
    return singleton, double, profiles, masks, popcount, caps


class _Half:
    def __init__(self, singleton: list[int], double: list[int], popcount: np.ndarray):
        self.n = len(singleton)
        self.coefficients = [(1, -1)] * self.n + [(0, 2, -2)] * len(double)
        self.characters = np.array([1 - 2*(popcount[np.arange(len(popcount)) & a] & 1)
                                    for a in (*singleton, *double)], dtype=np.int8)
        self.lookup = popcount
        self.negative_odd = np.arange(1 << self.n, dtype=np.int32)
        self.negative_even = np.zeros_like(self.negative_odd)
        self.live_even = np.zeros_like(self.negative_odd)
        for j in range(len(double)):
            base = self.negative_even
            self.negative_even = np.concatenate((base, base, base | (1 << j)))
            base = self.live_even
            self.live_even = np.concatenate((base, base | (1 << j), base | (1 << j)))
            self.negative_odd = np.tile(self.negative_odd, 3)
        self.rows_odd = self._masks(self.characters[:self.n])
        self.rows_even = self._masks(self.characters[self.n:])

    @staticmethod
    def _masks(characters: np.ndarray) -> np.ndarray:
        idx = np.arange(len(characters), dtype=np.int32)
        return (1 << idx) @ (characters < 0)

    def fingerprints(self, high: np.ndarray, weights: np.ndarray) -> np.ndarray:
        scalar = self.characters[:, high].astype(np.uint64) @ weights
        sums = np.zeros(1, dtype=np.uint64)
        for a, choices in zip(scalar, self.coefficients, strict=True):
            terms = np.asarray(choices, dtype=np.int64).astype(np.uint64) * a
            sums = (sums + terms[:, None]).reshape(-1)
        return sums

    def score(self, y: int, indices: np.ndarray) -> np.ndarray:
        live = self.live_even[indices]
        return (self.n - 2*self.lookup[self.negative_odd[indices] ^ self.rows_odd[y]]
                + 2*self.lookup[live] - 4*self.lookup[(self.negative_even[indices] ^ self.rows_even[y]) & live])


def _replay(
    singleton: list[int], double: list[int], profiles: list[int], masks: np.ndarray, popcount: np.ndarray,
    caps: np.ndarray,
) -> None:
    left = _Half(singleton[:9], double[:4], popcount)
    right = _Half(singleton[9:], double[4:], popcount)
    weights = np.random.default_rng(16).integers(0, np.iinfo(np.uint64).max, len(masks), dtype=np.uint64)
    low_mask = len(popcount) - 1
    for profile in profiles:
        pattern = masks ^ profile
        cap = caps + 2*(popcount[pattern & low_mask] + popcount[pattern >> 13] + popcount) - 39
        high = np.flatnonzero(cap == 1)
        a = left.fingerprints(high, weights[high])
        b = np.sum(weights[high]) - right.fingerprints(high, weights[high])
        # A fingerprint collision only adds a candidate; every matched pair is checked exactly.
        order = np.argsort(a)
        ordered = a[order]
        first = np.searchsorted(ordered, b)
        offsets = np.cumsum(np.searchsorted(ordered, b, side="right") - first)
        check = np.argsort(cap)
        check = np.concatenate((check[cap[check] > 1], high))
        for j in range(0, int(offsets[-1]), 65536):
            positions = np.arange(j, min(j + 65536, int(offsets[-1])))
            right_index = np.searchsorted(offsets, positions, side="right")
            previous = np.where(right_index == 0, 0, offsets[right_index - 1])
            left_index = order[first[right_index] + positions - previous]
            for y in check:
                bound = cap[y]
                if not len(left_index):
                    break
                if bound >= len(singleton) + 2*len(double):
                    continue
                score = left.score(y, left_index) + right.score(y, right_index)
                keep = score == 1 if bound == 1 else np.abs(score) <= bound
                left_index, right_index = left_index[keep], right_index[keep]
            assert not len(left_index), (profile, left_index[0], right_index[0])


def _verify_block(
    counts: Counter[int], executable: Path | None, beta: int, split: tuple[int, int] | None,
) -> None:
    data = _projection_data(counts, beta, split)
    if executable is None:
        _replay(*data)
    else:
        odd, double, profiles, masks, _, caps = data
        lines = [(len(odd), len(double), len(profiles)), (*odd, *double), profiles, masks, caps]
        text = "\n".join(" ".join(map(str, line)) for line in lines) + "\n"
        subprocess.run([str(executable.resolve(strict=True))], input=text, text=True, check=True)


def verify_mcp19_peak20_certificate(counts: Counter[int], executable: Path | None = None) -> None:
    """Replay the exact block proof, optionally with the compiled C++ accelerator."""
    _verify_block(counts, executable, 7, None)


def verify_mcp19_mixed_171(grid: np.ndarray, executable: Path | None = None) -> None:
    """Exclude nonconstant mod-four characters at peak 20 after checking the beta=7 block."""
    counts = Counter(map(int, grid.flat))
    _verify_block(counts, executable, 6, None)
    # The beta=7 exclusion has already been checked by verify_mcp19_peak20_certificate.
    maps = [dict(zip(map(int, grid.flat), map(int, np.rot90(g, k).flat), strict=True))
            for g in (grid, grid.T) for k in range(4)]
    common = set(_span(PROJECTION_BASIS))
    for image in maps:
        common.intersection_update(_span(tuple(image[g] for g in PROJECTION_BASIS)))
    assert len(common) == 16
    span = {0: 0}
    basis = []
    for g in map(int, grid[0]):
        if g not in span:
            bit = 1 << len(basis)
            span.update({h ^ g: a | bit for h, a in span.items()})
            basis.append(g)
    assert len(basis) == 16
    remaining = common - {0}
    while remaining:
        h = min(remaining)
        orbit = {_xor_indices(span[h], [image[g] for g in basis]) for image in maps}
        assert h in orbit and orbit <= common
        remaining.difference_update(orbit)
        for phase in (0, 1):
            _verify_block(counts, executable, 7, (h, phase))
