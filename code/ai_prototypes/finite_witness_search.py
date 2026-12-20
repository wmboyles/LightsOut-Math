"""Search compressed Lights Out witnesses with an odd base divisible by 3.

An invariant GCD of degree D contains only irreducibles of degree at most D.
Group those irreducibles by their lifted Fibonacci ranks: all in a group
occur together exactly when the rank divides the base. Compress a witness
to the LCM of 3 and the ranks of its factors, and discard LCMs as soon as
the low-degree factors alone exceed D. Exact GCDs check the survivors for
additional factors of degree greater than D.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
from math import lcm
from pathlib import Path
from time import perf_counter

from sympy import factorint

from kernel_size import grid_nullity
from polynomials import GF2Polynomial


TABLE = Path(__file__).resolve().parents[1] / "serialization" / "b159257.txt"


def _irreducibles(limit: int):
    """Monic irreducibles other than y, tabulated by degree."""
    catalog: list[list[int]] = [[]]
    for degree in range(1, limit + 1):
        size = 1 << (degree - 1)
        composite = bytearray(size)
        for factor_degree in range(1, degree // 2 + 1):
            quotient_top = 1 << (degree - factor_degree)
            for factor in catalog[factor_degree]:
                for quotient in range(quotient_top + 1, quotient_top << 1, 2):
                    product = 0
                    while quotient:
                        bit = quotient & -quotient
                        product ^= factor << (bit.bit_length() - 1)
                        quotient ^= bit
                    composite[(product >> 1) & (size - 1)] = 1
        irreducibles = [(size + i) * 2 + 1 for i, flag in enumerate(composite) if not flag]
        catalog.append(irreducibles)
        yield degree, irreducibles


def _lift_to_roots_of_unity(q: int) -> int:
    """Compute z^(2e) q((z^4 + z^3 + z + 1)/z^2) for e = deg q."""
    degree = q.bit_length() - 1
    poly = 1
    for step in range(1, degree + 1):
        poly ^= (poly << 4) ^ (poly << 3) ^ (poly << 1)
        if q & (1 << (degree - step)):
            poly ^= 1 << (2 * step)
    return poly


def _monomial_power_is_one(exponent: int, modulus: int) -> bool:
    value = 1
    modulus_length = modulus.bit_length()
    for bit in bin(exponent)[2:]:
        value = GF2Polynomial._square_bits(value)
        if bit == "1":
            value <<= 1
        while value.bit_length() >= modulus_length:
            value ^= modulus << (value.bit_length() - modulus_length)
    return value == 1


@cache
def _order_multiple(field_degree: int) -> tuple[int, tuple[int, ...]]:
    exponent = (1 << (2 * field_degree)) - 1
    return exponent, tuple(int(p) for p in factorint(exponent))


def _rank(q: int, degree: int) -> int:
    """Fibonacci rank of q(x^2 + x), for irreducible q with q(0) = 1."""
    modulus = _lift_to_roots_of_unity(q)
    # The y^(e-1) coefficient is the trace; trace 1 requires a quadratic extension for x.
    # Solving z^2+x*z+1=0 can require one more quadratic extension.
    field_degree = degree * (2 if q & (1 << (degree - 1)) else 1)
    rank, primes = _order_multiple(field_degree)
    if not _monomial_power_is_one(rank, modulus):
        raise ArithmeticError(f"Rank multiple failed for q={q:#x}")
    for prime in primes:
        while rank % prime == 0 and _monomial_power_is_one(rank // prime, modulus):
            rank //= prime
    return rank


def _rank_weights(limit: int, batch_size: int, *, report: bool = False) -> Counter[int]:
    weights: Counter[int] = Counter()
    for degree, polys in _irreducibles(limit):
        for start in range(0, len(polys), batch_size):
            batch = polys[start : start + batch_size]
            started = perf_counter()
            for q in batch:
                weights[_rank(q, degree)] += degree
            if report:
                print(
                    f"ranks degree={degree} items={start + 1}-{start + len(batch)}/{len(polys)} "
                    f"seconds={perf_counter() - started:.3f}",
                    flush=True,
                )
    return weights


def _candidate_bases(weights: Counter[int], target_degree: int) -> list[int]:
    @cache
    def small_degree(base: int) -> int:
        result = 0
        for rank, weight in weights.items():
            if base % rank == 0:
                result += weight
                if result > target_degree:
                    break
        return result

    initial_degree = small_degree(3)
    if initial_degree >= target_degree:
        return [3] if initial_degree == target_degree else []
    active = {3}
    complete: set[int] = set()
    for rank in sorted(weights):
        if weights[rank] > target_degree:
            continue
        added = set()
        for base in active:
            combined = lcm(base, rank)
            if combined in active or combined in complete or combined in added:
                continue
            degree = small_degree(combined)
            if degree == target_degree:
                complete.add(combined)
            elif degree < target_degree:
                added.add(combined)
        active.update(added)
    return sorted(complete)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--degree", type=int, default=18, help="Invariant GCD degree at the odd base")
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--max-base", type=int, default=1_000_001, help="Largest odd base to evaluate directly")
    options = parser.parse_args()
    if min(options.degree, options.batch_size, options.max_base) < 1:
        parser.error("degree, batch size, and maximum base must be positive")

    started = perf_counter()
    weights = _rank_weights(options.degree, options.batch_size, report=True)
    print(f"rank census distinct_ranks={len(weights)} seconds={perf_counter() - started:.3f}", flush=True)

    started = perf_counter()
    candidates = _candidate_bases(weights, options.degree)
    print(f"pruned candidates={len(candidates)} seconds={perf_counter() - started:.3f}", flush=True)

    saved = dict(tuple(map(int, line.split())) for line in TABLE.read_text().splitlines())
    target = 4 * options.degree
    pending = []
    matches = 0
    for start in range(0, len(candidates), options.batch_size):
        batch = candidates[start : start + options.batch_size]
        known = checked = skipped = 0
        started = perf_counter()
        for base in batch:
            check_started = perf_counter()
            if base - 1 in saved:
                nullity = saved[base - 1]
                known += 1
            elif base <= options.max_base:
                nullity = grid_nullity(base - 1)
                checked += 1
            else:
                pending.append(base)
                skipped += 1
                continue
            if nullity < target:
                raise ArithmeticError(f"Degree filter predicted at least {target} at b={base}, got {nullity}")
            print(f"base={base} d(b-1)={nullity} seconds={perf_counter() - check_started:.3f}", flush=True)
            if nullity == target:
                matches += 1
                print(f"hit b={base} d(b-1)={target} n={2 * base - 1} d(n)={2 * target + 2}", flush=True)
        print(
            f"witnesses items={start + 1}-{start + len(batch)}/{len(candidates)} "
            f"known={known} checked={checked} skipped={skipped} seconds={perf_counter() - started:.3f}",
            flush=True,
        )
    print(f"matches={matches} pending bases ({len(pending)}): {pending}", flush=True)


if __name__ == "__main__":
    main()
