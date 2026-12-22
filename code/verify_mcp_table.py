"""Verify the intervals in serialization/min_clicks_answers.txt."""

import re
from math import comb
from pathlib import Path

import numpy as np

from kernel_size import f_pair
from polynomials import GF2Polynomial
from verify_mcp_bounds import SEED_BOUNDS, max_walsh, verify_bounds, verify_split


def label_counts(n: int) -> tuple[int, dict[int, int]]:
    mask = (1 << n) - 1
    pivots: dict[int, tuple[int, int]] = {}
    basis: list[list[int]] = []

    def chase(first: int) -> tuple[list[int], int]:
        previous, current = 0, first
        rows = []
        for _ in range(n):
            rows.append(current)
            previous, current = current, (
                previous ^ current ^ (current << 1) ^ (current >> 1)
            ) & mask
        return rows, current

    for i in range(n):
        first = 1 << i
        _, tail = chase(first)
        while tail and tail.bit_length() in pivots:
            p, x = pivots[tail.bit_length()]
            tail, first = tail ^ p, first ^ x
        if tail:
            pivots[tail.bit_length()] = tail, first
        else:
            basis.append(chase(first)[0])

    d = len(basis)
    assert GF2Polynomial.gcd(*f_pair(n)).degree == d
    if not d:
        return 0, {0: n*n}
    row_bytes = (n+7)//8
    raw = b"".join(row.to_bytes(row_bytes, "little") for b in basis for row in b)
    packed = np.frombuffer(raw, dtype=np.uint8).reshape(d, n, row_bytes)
    bits = np.unpackbits(packed, axis=2, count=n, bitorder="little")
    labels = np.packbits(bits.transpose(1, 2, 0), axis=2, bitorder="little")
    codes = np.ascontiguousarray(labels).view(f"V{(d+7)//8}").ravel()
    values, counts = np.unique(codes, return_counts=True)
    return d, {int.from_bytes(bytes(g), "little"): int(c) for g, c in zip(values, counts)}


def sphere_lower(active: int, dimension: int) -> int:
    r = active//2
    term = comb(active, r)
    volume = (1 << (active-1)) + (term//2 if active % 2 == 0 else 0)
    target = 1 << (active-dimension)
    while r > 0 and volume-term >= target:
        volume -= term
        term = term*r//(active-r+1)
        r -= 1
    return r


def odd_basis(odd: list[int]) -> list[int]:
    pivots: dict[int, int] = {}
    basis = []
    for label in odd:
        reduced = label
        while reduced and reduced.bit_length() in pivots:
            reduced ^= pivots[reduced.bit_length()]
        if reduced:
            pivots[reduced.bit_length()] = reduced
            basis.append(label)
    return basis


def witness_peak(odd: list[int]) -> int:
    basis = odd_basis(odd)
    k, rank = len(odd), len(basis)
    # A union bound over the 2**rank distinct restrictions of the characters.
    i, term, tail = 0, 1, 1
    cutoff = 1 << (k-rank)
    while tail < cutoff:
        i += 1
        term = term*(k-i+1)//i
        tail += term
    peak = k-2*i
    if rank <= 19:
        coords = {0: 0}
        for j, g in enumerate(basis):
            coords.update({x ^ g: value ^ (1 << j) for x, value in coords.items()})
        coefficients = np.zeros(len(coords), dtype=np.int32)
        coefficients[[coords[g] for g in odd]] = -1
        peak = min(peak, max_walsh(coefficients))
    return peak


def projection_peak(odd: list[int]) -> int:
    odd_set = set(odd)
    best = 0
    for order in (odd, sorted(odd, key=lambda x: (x.bit_count(), x)), odd[::-1]):
        span = {0}
        size = 0
        for g in order[:1000]:
            if g in span or any(g ^ h in odd_set for h in span if h):
                continue
            span.update({g ^ h for h in span})
            size += 1
            if size == 12:
                return size
        best = max(best, size)
    return best


def certified_interval(n: int, seeds: dict[int, tuple[int, int]]) -> tuple[int, int]:
    d, counts = label_counts(n)
    zero = counts.get(0, 0)
    active = n*n-zero
    odd = sorted(g for g, count in counts.items() if g and count % 2)
    if not odd:
        return zero + active//2, zero + active//2

    upper_peak = witness_peak(odd)
    lower_peak = projection_peak(odd)
    lower_peak += (active-lower_peak) % 2
    for side, (lo, hi) in seeds.items():
        q, remainder = divmod(n+1, side+1)
        if not remainder and q % 2 and d == SEED_BOUNDS[side].dimension:
            lower_peak, upper_peak = max(lower_peak, lo), min(upper_peak, hi)
    if d == 18 and (n+1) % 102 == 0 and (n+1)//102 % 2:
        lo, hi = seeds[33]
        lower_peak, upper_peak = max(lower_peak, lo), min(upper_peak, hi)

    lower = zero + max(sphere_lower(active, d), (active-upper_peak)//2)
    upper = zero + (active-lower_peak)//2
    assert lower <= upper, (n, lower, upper)
    return lower, upper


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so the certificate checks are enabled.")
    seeds = {side: verify_bounds(side, cert) for side, cert in SEED_BOUNDS.items()}
    verify_split(5, 33, 101, 197)
    _, five_counts = label_counts(5)
    assert all(count % 2 == 0 for g, count in five_counts.items() if g)
    path = Path(__file__).with_name("serialization") / "min_clicks_answers.txt"
    intervals: dict[int, tuple[int, int]] = {}
    for line in path.read_text().splitlines():
        if not re.match(r"\d+ ", line) or re.fullmatch(r"\d+ \d+", line):
            continue
        match = re.fullmatch(r"(\d+) (\d+) <= \? (<=|<) (\d+)(?: \([^)]+\))?", line)
        assert match is not None, line
        n, low, high = map(int, (match[1], match[2], match[4]))
        assert n not in intervals, n
        intervals[n] = low, high - (match[3] == "<")
    for n, (low, high) in intervals.items():
        proved_low, proved_high = certified_interval(n, seeds)
        assert low <= proved_low <= proved_high <= high, (n, low, high, proved_low, proved_high)
        print(f"{n} {proved_low} <= ? <= {proved_high}")
    print(f"Verified {len(intervals)} intervals.")


if __name__ == "__main__":
    main()
