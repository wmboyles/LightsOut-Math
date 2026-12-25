"""Search for harder Lights Out boards by mutating verified region profiles."""

import argparse
import json
from math import isfinite
from pathlib import Path
import subprocess
from time import monotonic

import numpy as np

from mcp19_quotient_certificate import _extend_basis, _span
from region_separator import walsh_transform
from verify_mcp_bounds import SEED_BOUNDS, verify_seed


def _fitness(scores: np.ndarray, target: int) -> np.ndarray:
    excess = np.maximum(scores - target, 0)
    tail = np.maximum(scores - target + 8, 0)
    return 32 * excess**2 + tail**2


def _pair_fitness(
    scores: np.ndarray, labels: np.ndarray, signs: np.ndarray, target: int
) -> np.ndarray:
    """Score all pairs of distinct unit mutations (an imbalance change of two)."""
    plus = _fitness(scores + 4, target)
    minus = _fitness(scores - 4, target)
    first = plus - minus
    cross = plus + minus - 2 * _fitness(scores, target)
    walsh_transform(first)
    walsh_transform(cross)
    # Expanding the change in loss in the two Walsh characters gives these
    # three terms and an additive constant shared by every pair.
    one = signs * first[labels]
    pair = one[:, None] + one + signs[:, None] * signs * cross[labels[:, None] ^ labels]
    pair[labels[:, None] == labels] = np.iinfo(np.int64).max
    return pair


def _scores(profile: np.ndarray, labels: np.ndarray, size: int) -> np.ndarray:
    scores = np.zeros(size, dtype=np.int64)
    scores[labels] = profile
    walsh_transform(scores)
    return scores


def search(n: int, seconds: float, seed: int, output: Path | None = None) -> int:
    if not __debug__:
        raise RuntimeError("Run without -O so seed verification is enabled.")
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be finite and positive.")
    cert = SEED_BOUNDS.get(n)
    if cert is None or cert.dimension > 16:
        raise ValueError("This search requires a verified seed of nullity at most 16.")
    counts, witness, peak_lower, peak = verify_seed(n, cert)
    labels = np.array(sorted(set(counts) - {0}), dtype=np.int32)
    sizes = np.array([counts[g] for g in labels], dtype=np.int64)
    size = 1 << cert.dimension
    mean = (n*n + counts[0]) // 2
    parity = np.fromiter((i.bit_count() & 1 for i in range(size)), dtype=np.int8, count=size)
    chars = 1 - 2 * parity[labels[:, None] & np.arange(size, dtype=np.int32)]
    best = witness[labels].astype(np.int64)
    archive = {int(best.sum()) % 8: (peak, best.copy())}
    print(f"Seed: MCP({n}) >= {mean - peak//2}; testing mutations for {seconds:g}s",
          flush=True)

    def record(profile: np.ndarray, scores: np.ndarray, round_number: int) -> None:
        nonlocal best, peak
        value = int(scores.max())
        phase = int(scores[0]) % 8
        if phase not in archive or value < archive[phase][0]:
            archive[phase] = value, profile.copy()
        if value >= peak:
            return
        if (np.any(abs(profile) > sizes) or np.any((profile - sizes) % 2)
                or not np.array_equal(scores, _scores(profile, labels, size))):
            raise RuntimeError("The improved profile failed independent Walsh verification.")
        best, peak = profile.copy(), value
        radius = mean - peak//2
        print(f"Restart {round_number}: verified MCP({n}) >= {radius} (peak {peak})",
              flush=True)
        if output is not None:
            result = {
                "board": n, "minimum_clicks": radius, "peak": peak,
                "imbalances": dict(zip(map(int, labels), map(int, best))),
            }
            output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    deadline = monotonic() + seconds
    next_report = monotonic() + 60
    turn = 0
    while monotonic() < deadline and peak > peak_lower:
        turn += 1
        profiles = list(archive.values())
        profile = (best if turn % 3 else profiles[rng.integers(len(profiles))][1]).copy()
        if turn > 1:
            donor = profiles[rng.integers(len(profiles))][1]
            take = rng.integers(len(labels), size=int(rng.integers(1, 13)))
            profile[take] = donor[take]
            for idx in rng.integers(len(labels), size=int(rng.integers(2, 20))):
                step = -2 if rng.integers(2) else 2
                if abs(profile[idx] + step) <= sizes[idx]:
                    profile[idx] += step
        scores = _scores(profile, labels, size)
        record(profile, scores, turn)
        for _ in range(80):
            if monotonic() >= deadline or peak <= peak_lower:
                break
            negative, positive = np.flatnonzero(profile > -sizes), np.flatnonzero(profile < sizes)
            indices = np.concatenate((negative, positive))
            signs = np.concatenate((np.full(len(negative), -1), np.ones(len(positive), int)))
            target = peak - (2 if turn % 4 else 6)
            fitness = _pair_fitness(scores, labels[indices], signs, target)
            threshold = int((2*_fitness(scores, target)
                             - _fitness(scores + 4, target) - _fitness(scores - 4, target)).sum())
            smallest = int(fitness.min())
            if smallest > threshold:
                if rng.random() >= 0.25:
                    break
                chosen = [int(rng.integers(len(indices)))]
            else:
                loc = rng.choice(np.flatnonzero(fitness == smallest))
                chosen = np.unravel_index(loc, fitness.shape)
            for j in chosen:
                i, sign = indices[j], signs[j]
                profile[i] += 2 * sign
                scores += (2 * sign) * chars[i]
            record(profile, scores, turn)
        if monotonic() >= next_report:
            print(f"{turn} restarts so far; verified lower bound {mean - peak//2}", flush=True)
            next_report = monotonic() + 60
    print(f"{turn} restarts; verified MCP({n}) >= {mean - peak//2}", flush=True)
    return mean - peak//2


def verify_mcp19_neighborhood(executable: Path) -> None:
    """Check the eight-toggle neighborhood of the 165-click witness."""
    if not __debug__:
        raise RuntimeError("Run without -O so seed verification is enabled.")
    counts, profile, _, peak = verify_seed(19, SEED_BOUNDS[19])
    scores = profile.copy()
    walsh_transform(scores)
    assert peak == 32 and np.all(scores % 8 == 0)
    first, second = (np.flatnonzero(scores == s) for s in (32, 24))
    lines = [f"{len(first)} {len(second)}"]
    for g, size in sorted(counts.items()):
        if g:
            pressed = (size - int(profile[g])) // 2
            lines.extend([f"{g} 0"] * pressed)
            lines.extend([f"{g} 1"] * (size - pressed))
    lines.extend(map(str, first))
    lines.extend(map(str, second))
    subprocess.run([str(executable.resolve(strict=True))], input="\n".join(lines) + "\n",
                   text=True, check=True)


def verify_mcp23_neighborhood(executable: Path) -> None:
    """Check the eight-toggle neighborhood in the exact odd-label projection."""
    if not __debug__:
        raise RuntimeError("Run without -O so seed verification is enabled.")
    counts, profile, _, peak = verify_seed(23, SEED_BOUNDS[23])
    odd = [g for g, size in counts.items() if g and size % 2]
    span = _span(_extend_basis(odd, 14)[:13])
    assert len(span) == 8192 and set(odd) <= span.keys()
    assert all(not profile[g] for g in counts if g not in span)
    score = np.zeros(8192, dtype=np.int16)
    labels = sorted((span.keys() & counts.keys()) - {0})
    score[[span[g] for g in labels]] = profile[labels]
    walsh_transform(score)
    assert peak == score.max() == 16
    top = np.flatnonzero(score == peak)
    lines = [f"{len(top)} 0"]
    for g in labels:
        pressed = (counts[g] - int(profile[g])) // 2
        lines.extend([f"{span[g]} 0"] * pressed)
        lines.extend([f"{span[g]} 1"] * (counts[g] - pressed))
    assert len(lines) == 297
    lines.extend(map(str, top))
    subprocess.run([str(executable.resolve(strict=True)), "23"], input="\n".join(lines) + "\n",
                   text=True, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=int)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Write any improved witness as JSON.")
    parser.add_argument("--neighborhood-replay", type=Path,
                        help="Check the 19 or 23 seed with a C++20 build of mcp19_witness_replay.cpp.")
    args = parser.parse_args()
    if args.neighborhood_replay is not None:
        if args.board == 19:
            verify_mcp19_neighborhood(args.neighborhood_replay)
        elif args.board == 23:
            verify_mcp23_neighborhood(args.neighborhood_replay)
        else:
            parser.error("--neighborhood-replay requires board 19 or 23")
    else:
        search(args.board, args.seconds, args.seed, args.output)


if __name__ == "__main__":
    main()
