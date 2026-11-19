"""Finite arithmetic certificate for the four-point lemma in signed_cube.tex."""

from collections.abc import Iterator
from math import gcd


def odd_prime_divisors(n: int) -> Iterator[int]:
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            yield divisor
            while n % divisor == 0:
                n //= divisor
        divisor += 2
    if n > 1:
        yield n


def main() -> None:
    limit = 9072  # 4 * (54 * 24 + 27 * 36) in the four-point lemma
    cyclotomic = [(1 << n) - 1 for n in range(limit + 1)]
    candidates = []
    largest = (0, 0)
    for f in range(1, limit + 1):
        # All proper-divisor factors have now been removed from this entry.
        phi = cyclotomic[f]
        for multiple in range(2 * f, limit + 1, f):
            cyclotomic[multiple] //= phi
        common = gcd(phi, pow(9, f, phi) - 1)
        largest = max(largest, (common, f))
        for p in odd_prime_divisors(common):
            if phi % (p * p) == 0:
                candidates.append((f, p))

    print("Maximum gcd and its degree:", largest)
    print("Candidate (degree, prime) pairs:", candidates)


if __name__ == "__main__":
    main()
