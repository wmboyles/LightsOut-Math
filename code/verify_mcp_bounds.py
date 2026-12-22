"""Verify the finite seed checks used in tex/conjectures/conjectures.tex."""

from collections import Counter
from dataclasses import dataclass
from functools import cache

import numpy as np

from board_math import kernel_basis
from kernel_size import f_pair
from polynomials import GF2Polynomial


@dataclass(frozen=True)
class Bounds:
    dimension: int
    zero_labels: int
    projection: tuple[int, ...]
    sign_mask: int
    peak: int
    quadratic_signs: bool = False
    even_coefficients: tuple[tuple[int, int], ...] = ()
    odd_quotient: bool = False


# Normally bit i of sign_mask selects -1 for the ith nonzero odd label in
# increasing order. Quadratic masks instead select pairs of set bits in a label.
SEED_BOUNDS = {
    19: Bounds(
        16, 1,
        (10400, 27392, 27676, 21824, 57358, 33081,
         8866, 10752, 6848, 33288, 5136),
        0xCB36BEEE3F36B12E72D57C2D8CB839E2B5B41771E39A0B0F1B1F2383A4,
        36, even_coefficients=((0x44, 2),), odd_quotient=True,
    ),
    23: Bounds(
        14, 9,
        (0x155, 0x1000, 0x2200, 0x280A, 0x2DAC, 0x371C),
        0x6FF38FAE84C595506C97BCCCA90AF6A2C693DB4C,
        32,
    ),
    30: Bounds(
        20, 0,
        (0x22, 0x2A2A, 0x4005, 0x14401, 0x2A000, 0x50455, 0x65925,
         0x6B06C, 0x76C77, 0x8A2AA, 0x8AA00, 0xAC6DC, 0xC1C00, 0xDB1DC, 0xED58E),
        int("e9afd64921b5ba1a817828f9c45036d42dd7a02d5db5c3d6427723e9322822024"
            "c60785eca0798480e4dd28c58904392ce12c350c8595204cc9fb10bfebd9a6dfdf"
            "20828a58dd8d38aee8481e60", 16),
        108,
    ),
    32: Bounds(
        20, 0,
        (0x2AA, 0x401, 0x1015, 0x3838, 0x14400, 0x1AC00, 0x1B1DC,
         0x2BCC5, 0x6DC77, 0xA0A82, 0xA8A2A, 0xAAA00, 0xB1B1C, 0xE0000, 0xF0A1D),
        int("1fbd8edd17b636c6e2315493f8163d694302091ad6b725d3cb352d9392a009726"
            "b069f190145ab4b0706f7ff1dabc5599c30f62fac500c102c3fd8b279322ba090"
            "34d2fd8f7f341126245566bb34d0b0be153dc51b70bbdae8770ec3ac", 16),
        120,
    ),
    33: Bounds(
        16, 1,
        (0x110, 0x380, 0x1541, 0x1AB7, 0x20A2, 0x22A2,
         0x5040, 0x5555, 0x8000, 0xAB07, 0xAC70, 0xB6AC),
        int("84606b693b1f96634894805a246bc04ed728aa30e614f7ebca1e402924d6a1c206"
            "7ecd19f2e87273cbafefec7afe66f0", 16),
        68,
    ),
    59: Bounds(
        22, 53,
        (0x1001, 0x221D, 0x28AA, 0xEEE0, 0x228A0, 0xA2AB7, 0x101000,
         0x1B6DC7, 0x1DAB1C, 0x22020A, 0x2A8835, 0x2A8A02, 0x31DAAB,
         0x3BB838, 0x3BBB60),
        int("26818202e21d0d9bfde5ad8b56957bfe4dcd45ffdead3e1e16dffe2e0a4aab52"
            "dfa24ed8744dd86c05fdfb5d318f17ad68ec8529c1283a472f4c46f0cfe0d5e54"
            "4a278c2ce7b17bd34dfe7866ac49a2a23408069ceba9becce240e472ebf5d926"
            "bac7bbdb8", 16),
        116,
    ),
    62: Bounds(
        24, 0,
        (0x414, 0x10540, 0x1C007, 0x2AA00, 0x141005, 0x155010, 0x1B06C0,
         0x20A028, 0x3BB638, 0x4221F7, 0x6C7070, 0x880AA2, 0xAA8888, 0xAFA241,
         0xB76C1B, 0xDB6036),
        0x2D7203371EAA9226036D75E98205E5F7335B968582FCA932DCFD93A4A5624291761E4,
        280, quadratic_signs=True,
    ),
    154: Bounds(
        24, 240,
        (0x6ADC, 0x50414, 0xAA280, 0x155000, 0x2280A2, 0x2A0000, 0x3B838E,
         0x440450, 0x4DC0CF, 0x4E9B4F, 0x514444, 0x752399, 0xA0A88A, 0xB76B07,
         0xDC6ADC, 0xDDDDC0),
        0x6767C1013E4341C8205B64C6050393D7ED5B0E37E01145220752D6D7E3A37F1621E37,
        120, quadratic_signs=True,
    ),
    164: Bounds(
        24, 256,
        (0x55045, 0x55400, 0x150540, 0x220000, 0x2A02AA, 0x2A2020, 0x50A279,
         0x551415, 0x68A299, 0x6DC6DC, 0x828A00, 0x8894AF, 0xA8A282, 0xAB6C6B,
         0xB3CFF9, 0xB6ADB0),
        0x6F325F808578FB67D238F97A2AD566F567EE1A3B6D838054097F18BB12A1FD4926F33,
        128, quadratic_signs=True,
    ),
    169: Bounds(
        24, 129,
        (0x80820, 0x882A8, 0xE0E00, 0x101001, 0x35B580, 0x400040, 0x411105,
         0x450015, 0x820822, 0xA08AA0, 0xA20A82, 0xA90291, 0xB1DB6C, 0xB77700,
         0xC6C707, 0xEEEED8),
        0xB178A5E874941C085002208595C1188F6AB433B9393E9966C4F5139194FBDED6BF1BF,
        156, quadratic_signs=True,
    ),
    204: Bounds(
        24, 0,
        (0x1B, 0x41445, 0x771C7, 0x100141, 0x150500, 0x155445, 0x200A22,
         0x282A22, 0x511155, 0x706C6C, 0x77776B, 0xA02A28, 0xAA882A, 0xAB6ADC,
         0xD15111, 0xDC07C7),
        0x97FE73C178B4E87AAA9CA9A4B1F6858BACB54DD1C6FBC497231C29D1ADD0A83B5E5F5,
        108, quadratic_signs=True,
    ),
}


def assert_quiet(labels: np.ndarray) -> None:
    padded = np.pad(labels, 1)
    assert np.array_equal(
        labels, padded[:-2, 1:-1] ^ padded[2:, 1:-1]
        ^ padded[1:-1, :-2] ^ padded[1:-1, 2:],
    )


@cache
def label_grid(n: int) -> tuple[int, np.ndarray]:
    basis = np.vstack(kernel_basis(n)).astype(np.int64)
    dimension = len(basis)
    assert GF2Polynomial.gcd(*f_pair(n)).degree == dimension
    labels = ((1 << np.arange(dimension, dtype=np.int64)) @ basis).reshape(n, n)
    assert_quiet(labels)
    return dimension, labels


def max_walsh(coefficients: np.ndarray) -> int:
    width = 1
    while width < coefficients.size:
        blocks = coefficients.reshape(-1, 2 * width)
        left, right = blocks[:, :width].copy(), blocks[:, width:].copy()
        blocks[:, :width] = left + right
        blocks[:, width:] = left - right
        width *= 2
    return int(coefficients.max())


def verify_bounds(n: int, bounds: Bounds) -> tuple[int, int]:
    dimension, labels = label_grid(n)
    counts = Counter(map(int, labels.flat))
    odd = sorted(g for g, count in counts.items() if g and count % 2)
    assert (dimension, counts[0]) == (bounds.dimension, bounds.zero_labels)
    assert sum(count for g, count in counts.items() if g) % 2 == 0

    span = {0}
    for label in bounds.projection:
        assert label not in span
        span.update({label ^ v for v in span})
    assert span.intersection(odd) == set(bounds.projection)
    lower = len(bounds.projection)
    if bounds.odd_quotient:
        assert span.intersection(counts) - {0} == set(bounds.projection)
        quotient = Counter(min(g ^ h for h in span) for g in odd if g not in span)
        odd_cosets = {g for g, count in quotient.items() if count % 2}
        assert len(odd_cosets) % 2 == 1
        character_set = odd_cosets | {0}
        assert any(
            min(a ^ b ^ h for h in span) not in character_set
            for a in odd_cosets for b in odd_cosets
        )
        lower += 3
    lower += lower % 2

    coefficients = np.zeros(1 << dimension, dtype=np.int32)
    if bounds.quadratic_signs:
        pairs = [(1 << i) | (1 << j) for i in range(dimension) for j in range(i)]
        assert 0 <= bounds.sign_mask < 1 << len(pairs)
        terms = [pair for i, pair in enumerate(pairs) if bounds.sign_mask >> i & 1]
        for label in odd:
            negative = sum(label & pair == pair for pair in terms) % 2
            coefficients[label] = 1 - 2 * negative
    else:
        assert 0 <= bounds.sign_mask < 1 << len(odd)
        for i, label in enumerate(odd):
            coefficients[label] = 1 - 2 * ((bounds.sign_mask >> i) & 1)
    for label, value in bounds.even_coefficients:
        assert label and label in counts and counts[label] % 2 == value % 2 == 0
        assert abs(value) <= counts[label] and coefficients[label] == 0
        coefficients[label] = value
    upper = max_walsh(coefficients)
    assert lower <= upper == bounds.peak
    return lower, upper


def reflected_labels(source: np.ndarray, n: int) -> np.ndarray:
    size = len(source)
    tile, offset = np.divmod(np.arange(n), size + 1)
    separator = offset == size
    index = np.where(separator, 0, np.where(tile % 2, size - 1 - offset, offset))
    return np.where(separator[:, None] | separator, 0, source[np.ix_(index, index)])


def verify_split(m: int, n: int, target: int, zero_labels: int) -> None:
    d_left, left = label_grid(m)
    d_right, right = label_grid(n)
    reflected_left = reflected_labels(left, target)
    reflected_right = reflected_labels(right, target)
    combined = reflected_left | (reflected_right << d_left)
    assert_quiet(combined)
    pivots: dict[int, int] = {}
    for value in map(int, combined[0]):
        while value:
            i = value.bit_length()
            if i not in pivots:
                pivots[i] = value
                break
            value ^= pivots[i]
    assert len(pivots) == d_left + d_right == label_grid(target)[0]

    counts = Counter(zip(map(int, reflected_left.flat), map(int, reflected_right.flat)))
    left_counts, right_counts = (Counter(map(int, grid.flat)) for grid in (left, right))
    assert counts[0, 0] == zero_labels
    assert {g for g, h in counts if g} == set(left_counts) - {0}
    assert {h for g, h in counts if h} == set(right_counts) - {0}
    assert {pair for pair, mult in counts.items() if any(pair) and mult % 2} == (
        {(g, 0) for g, mult in left_counts.items() if g and mult % 2}
        | {(0, h) for h, mult in right_counts.items() if h and mult % 2}
    )
    assert all(counts[g, 0] >= mult for g, mult in left_counts.items() if g)
    assert all(counts[0, h] >= mult for h, mult in right_counts.items() if h)


def verify_small_ranks() -> None:
    y = GF2Polynomial.from_number(0b110)  # x^2+x
    one = GF2Polynomial.from_number(1)
    gcd = GF2Polynomial.gcd
    expected_ranks = {
        3: {85},
        4: set(),
        5: {31, 33},
        6: {63, 155, 165, 205},
    }
    for degree, expected in expected_ranks.items():
        viable = set()
        for mask in range(1 << (degree - 1)):
            h = y**degree + one
            for j in range(1, degree):
                if mask >> (j - 1) & 1:
                    h += y**j
            derivative = GF2Polynomial.from_degrees(j - 1 for j in h.iter_degrees() if j % 2)
            if gcd(h, derivative) != one:
                continue
            previous, current = GF2Polynomial(), one
            for rank in range(1, 8193):
                if current == 0:
                    if gcd(*f_pair(rank - 1)).degree == 4 * degree:
                        viable.add(rank)
                    break
                previous, current = current, ((current << 1) + previous) % h
            else:
                raise AssertionError(f"Fibonacci rank not found for {h}")
        assert viable == expected, (degree, viable)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the certificate checks are enabled.")
    verify_small_ranks()
    verify_split(4, 16, 84, 128)
    verify_split(5, 33, 101, 197)
    _, five_labels = label_grid(5)
    assert all(mult % 2 == 0 for g, mult in Counter(map(int, five_labels.flat)).items() if g)
    for n, bounds in SEED_BOUNDS.items():
        lower, upper = verify_bounds(n, bounds)
        mean = (n * n + bounds.zero_labels) // 2
        print(f"Seed {n} (nullity {bounds.dimension}): {lower} <= peak <= {upper}; "
              f"{mean - upper // 2} <= MCP <= {mean - lower // 2}")
