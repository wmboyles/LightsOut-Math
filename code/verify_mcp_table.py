"""Verify the intervals in serialization/min_clicks_answers.txt."""

import argparse
import re
from math import comb
from pathlib import Path

import numpy as np

from kernel_size import f_pair
from polynomials import GF2Polynomial
from region_separator import label_counts
from verify_mcp_bounds import (
    SEED_BOUNDS, max_walsh, verify_bounds, verify_mcp19_board_peak, verify_mcp19_extended_peak,
    verify_split,
)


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


def certified_interval(
    n: int, seeds: dict[int, tuple[int, int]], *, mcp19_peak: int | None = None,
) -> tuple[int, int]:
    d, counts = label_counts(n)
    assert GF2Polynomial.gcd(*f_pair(n)).degree == d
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
    if n == 19:
        lower_peak = max(lower_peak, verify_mcp19_board_peak() if mcp19_peak is None else mcp19_peak)
    if n == 23:
        seed_lower, seed_upper = verify_bounds(n, SEED_BOUNDS[n])
        lower_peak, upper_peak = max(lower_peak, seed_lower), min(upper_peak, seed_upper)

    lower = zero + max(sphere_lower(active, d), (active-upper_peak)//2)
    upper = zero + (active-lower_peak)//2
    assert lower <= upper, (n, lower, upper)
    return lower, upper


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run without -O so the certificate checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mcp19-replay", type=Path, help="Compiled mcp19_peak20_replay accelerator")
    args = parser.parse_args()
    seeds = {side: verify_bounds(side, cert, transferable=True) for side, cert in SEED_BOUNDS.items()}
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
        mcp19_peak = verify_mcp19_extended_peak(args.mcp19_replay) if n == 19 else None
        proved_low, proved_high = certified_interval(n, seeds, mcp19_peak=mcp19_peak)
        assert low <= proved_low <= proved_high <= high, (n, low, high, proved_low, proved_high)
        print(f"{n} {proved_low} <= ? <= {proved_high}")
    print(f"Verified {len(intervals)} intervals.")


if __name__ == "__main__":
    main()
