"""Exclude a base-two Wieferich prime with 1000-smooth minimal torus cofactor.

See the smooth-cofactor argument in tex/ai_gen/prime_power_endpoint/pair_sums.tex.
All primality and non-power certificates here use only integer arithmetic.
"""

from collections.abc import Iterator
from functools import cache
from math import gcd

from signed_cube_certificate import odd_prime_divisors


def prime_divisors(n: int) -> Iterator[int]:
    if n % 2 == 0:
        yield 2
        while n % 2 == 0:
            n //= 2
    yield from odd_prime_divisors(n)


@cache
def prime(n: int) -> bool:
    return n >= 2 and next(prime_divisors(n)) == n


def order_two(p: int) -> int:
    f = p - 1
    for ell in prime_divisors(p - 1):
        while f % ell == 0 and pow(2, f // ell, p) == 1:
            f //= ell
    return f


@cache
def auxiliary_primes(ell: int) -> tuple[int, ...]:
    # A nonzero ell-th power modulo s has (s-1)/ell-th power one.
    result = []
    s = 1 + ell
    while len(result) < 20:
        if prime(s):
            result.append(s)
        s += ell
    return tuple(result)


def check() -> tuple[int, int, int]:
    bound = 1000
    support = [q for q in range(3, bound + 1, 2) if prime(q)]
    if any(pow(2, q - 1, q * q) == 1 for q in support):
        raise ArithmeticError("A Wieferich base prime needs a separate cofactor test")
    orders = {q: order_two(q) for q in support}
    D = set(orders.values()) | {1, 6}  # Bang's exceptional exponents
    candidates = D | {ell * d for ell in support for d in D}
    large = tests = 0
    max_order = 0
    for f in sorted(candidates):
        rho = f // gcd(f, 2)
        if any(f // ell not in D for ell in prime_divisors(f) if ell != 2):
            continue
        residual = (1 << rho) + (1 if f % 2 == 0 else -1)
        for q, d in orders.items():
            if f % d == 0 and (f % 2 or (f // d) % 2):
                while residual % q == 0:
                    residual //= q
        if residual <= bound * bound:
            continue
        large += 1
        max_order = max(max_order, f)
        # A base exceeding the smoothness bound is larger than 2^9.
        upper = (residual.bit_length() - 1) // (bound.bit_length() - 1)
        for ell in range(2, upper + 1):
            if not prime(ell):
                continue
            if not any(pow(residual, (s - 1) // ell, s) not in (0, 1)
                       for s in auxiliary_primes(ell)):
                raise ArithmeticError(f"Uncertified case: order {f}, exponent {ell}")
            tests += 1
    return large, tests, max_order


if __name__ == "__main__":
    print("Large residuals, prime exponent tests, largest order:", check())
