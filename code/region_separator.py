"""
This module separates a n x n Lights Out grid into distinct regions
based on which "quiet patterns" (i.e. kernel elements)they are a part of.
"""

import numpy as np

from board_math import kernel


def label_counts(n: int) -> tuple[int, dict[int, int]]:
    """Count basis labels by chasing packed first rows, without enumerating the kernel."""
    if n < 1:
        raise ValueError("Board side length must be positive.")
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


def walsh_transform(coefficients: np.ndarray) -> None:
    """Evaluate character sums in place along the final, power-of-two axis."""
    width = 1
    while width < coefficients.shape[-1]:
        blocks = coefficients.reshape(-1, 2 * width)
        left, right = blocks[:, :width].copy(), blocks[:, width:].copy()
        blocks[:, :width] = left + right
        blocks[:, width:] = left - right
        width *= 2


def regions(n: int, k=None) -> dict[tuple, list[int]]:
    """
    Group all squares in the n x n board into distinct regions based on which "quiet patterns" they are a part of.
    """

    # Key: square number, Value: list of kernel patterns
    regions = dict[int, list[int]]()

    # This is useful if we've already computed the kernel once
    if k is None:
        k = kernel(n)

    for i, quiet in enumerate(k):
        for j in range(len(quiet)):
            if quiet[j] == 1:
                if j not in regions:
                    regions[j] = []

                regions[j].append(i)

    # TODO: Is this really the best data structure / dictionary arrangement for what we're eventually going to do with them?
    # Now group opposite way with key: region, value list of squares in that region
    regions2 = dict[tuple, list[int]]()
    # Convert all values to tuples
    for square_number in range(n * n):
        region_tuple = tuple(regions.get(square_number, [0]))
        if region_tuple not in regions2:
            regions2[region_tuple] = []

        regions2[region_tuple].append(square_number)

    return regions2


def regions_as_array(n: int) -> np.ndarray:
    """
    Transform the output of the regions function into an ndarray more suitable for display as an image.
    """

    regs = regions(n)

    reg_map = np.zeros(n ** 2, dtype=int)
    for i, square_list in enumerate(regs.values()):
        for square in square_list:
            reg_map[square] = i + 1
    reg_map = reg_map.reshape((n, n))

    return reg_map


def region_transform(regs: dict[tuple, list[int]]) -> np.ndarray:
    """
    Apply every quiet pattern to generate a set of constraints about a board that an board that uses the maximum number of clicks when solved optimally must satisfy.
    """

    # Maps regions to indices in constraint matrix
    region_dict = {region: i for i, region in enumerate(regs.keys())}

    # We shouldn't include the trivial 0 quiet pattern
    quiet_patterns = {quiet for region in regs.keys() for quiet in region} - {0}
    m = len(quiet_patterns) + 1

    # Array of constraints [A|b] where we want to maximize L^1(x) subject to Ax <= b; elements of x are non-negative integers.
    constraints = np.zeros((m, m + 1), int)

    for i, quiet_pattern in enumerate(quiet_patterns):
        quiet_pattern_regions = [region for region in regs if quiet_pattern in region]
        total = 0
        for quiet_pattern_region in quiet_pattern_regions:
            constraints[i, region_dict[quiet_pattern_region]] = 1
            total += len(regs[quiet_pattern_region])
        total //= 2
        constraints[i, -1] = total

    constraints[-1, -2] = 1
    constraints[-1, -1] = len(regs.get((0,), []))

    return constraints
