"""Find restricted nullity witnesses by combining compatible odd bases."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import cache
from math import gcd, lcm
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from sympy import n_order

from kernel_size import grid_nullity


TABLE = Path(__file__).resolve().parents[1] / "serialization" / "b159257.txt"
EXTRA_WITNESSES = {278355: 72, 5896137: 648}


class Witness(NamedTuple):
    base: int
    order: int
    nullity: int


class Combination(NamedTuple):
    result: Witness
    left: Witness
    right: Witness
    common: int


def _common_field_part(base: int, degree: int) -> int:
    return gcd(base, pow(2, 2 * degree, base) - 1)


def combine(left: Witness, right: Witness, known: dict[int, int]) -> Combination | None:
    """Apply the additive case of the field-degree theorem."""
    degree = gcd(left.order, right.order)
    common = _common_field_part(left.base, degree)
    if common != _common_field_part(right.base, degree) or common not in known:
        return None
    result = Witness(
        lcm(left.base, right.base),
        lcm(left.order, right.order),
        left.nullity + right.nullity - known[common],
    )
    return Combination(result, left, right, common)


def search_pairs(
    source: list[Witness], targets: set[int], known: dict[int, int]
) -> dict[int, Combination]:
    by_order = defaultdict(list)
    for witness in sorted(source):
        by_order[witness.order].append(witness)

    @cache
    def groups(order: int, degree: int) -> dict[int, dict[int, Witness]]:
        result = defaultdict(dict)
        for witness in by_order[order]:
            common = _common_field_part(witness.base, degree)
            # At equal degree, common part and nullity, use the smaller base.
            result[common].setdefault(witness.nullity, witness)
        return result

    best: dict[int, Combination] = {}
    orders = sorted(by_order)
    for i, a in enumerate(orders):
        for b in orders[i:]:
            degree = gcd(a, b)
            left_groups, right_groups = groups(a, degree), groups(b, degree)
            for common in left_groups.keys() & right_groups.keys():
                if common not in known:
                    continue
                baseline = known[common]
                for d1, left in left_groups[common].items():
                    for d2, right in right_groups[common].items():
                        target = d1 + d2 - baseline
                        if target not in targets:
                            continue
                        result = Witness(left.base * right.base // common, lcm(a, b), target)
                        hit = Combination(result, left, right, common)
                        if target not in best or hit < best[target]:
                            best[target] = hit
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=1000, help="Largest target base nullity")
    args = parser.parse_args()
    if args.limit < 4:
        parser.error("limit must be at least four")

    known = {1: 0}
    for line in TABLE.read_text().splitlines():
        n, nullity = map(int, line.split())
        if n % 2 == 0:
            known[n + 1] = nullity
    for base, nullity in EXTRA_WITNESSES.items():
        if nullity <= args.limit:
            if grid_nullity(base - 1) != nullity:
                raise ArithmeticError(f"Could not verify the input witness at base {base}")
            known[base] = nullity
    source = [
        Witness(base, int(n_order(2, base)), nullity)
        for base, nullity in known.items()
        if base % 3 == 0 and 0 < nullity <= args.limit
    ]
    targets = set(range(4, args.limit + 1, 4)) - {w.nullity for w in source}
    print(f"source_bases={len(source)} missing_targets={len(targets)}", flush=True)

    start = perf_counter()
    hits = search_pairs(source, targets, known)
    stage = 1
    while hits:
        print(f"round={stage} added={len(hits)} seconds={perf_counter() - start:.3f}", flush=True)
        frontier = []
        for target, hit in sorted(hits.items()):
            if hit.result.base in known and known[hit.result.base] != target:
                raise ArithmeticError(f"Conflicting nullities for {hit.result.base}")
            known[hit.result.base] = target
            frontier.append(hit.result)
            print(
                f"d({hit.result.base - 1})={target} "
                f"inputs={hit.left.base},{hit.right.base} shared={hit.common}",
                flush=True,
            )
        targets.difference_update(hits)
        source.extend(frontier)

        stage += 1
        start = perf_counter()
        hits = {}
        first_target = min(targets, default=args.limit + 1)
        for left in frontier:
            for right in source:
                if left.nullity + right.nullity < first_target:
                    continue
                hit = combine(left, right, known)
                if hit is None or hit.result.nullity not in targets:
                    continue
                target = hit.result.nullity
                if target not in hits or hit < hits[target]:
                    hits[target] = hit
    print(f"remaining={sorted(targets)}", flush=True)


if __name__ == "__main__":
    main()
