"""FIGLUT reproduction profile from the companion manual (Python 3.9+).

Run `python figlut_ref.py` for the self-tests.  For a layer, call
`gemv(x, outputs, mode="I")` per batch row.  x is a sequence of activation
values rounded to IEEE binary16 on entry.  outputs[n] is a sequence of
WeightGroup objects in K order; each group's stop is an exclusive K index.
The first plane is plane 0.  Pass physical bits 0/1, representing -1/+1.
The sample profile uses finite inputs, finite coefficients and finite FP32
results only, RNE, canonical +0 and gradual underflow.  This numeric oracle
models neither cycle timing nor the original authors' unpublished RTL.
"""

from dataclasses import dataclass
import math
import struct
from typing import Sequence


@dataclass(frozen=True)
class WeightGroup:
    stop: int
    planes: Sequence[Sequence[int]]
    alpha: Sequence[float]
    z: float = 0.0


def f32(value):
    """Round once to IEEE binary32 and canonicalize signed zero."""
    rounded = struct.unpack(">f", struct.pack(">f", value))[0]
    if not math.isfinite(rounded):
        raise ValueError("the reference profile requires finite FP32 values")
    return rounded if rounded != 0.0 else 0.0


def half_bits(value):
    word = int.from_bytes(struct.pack(">e", value), "big")
    if ((word >> 10) & 31) == 31:
        raise ValueError("the reference profile requires finite FP16 values")
    return word


def decode_half(word):
    return struct.unpack(">e", word.to_bytes(2, "big"))[0]


def align(words):
    """Map one finite binary16 segment to signed integers and a unit exponent."""
    parts = []
    for word in words:
        field = (word >> 10) & 31
        fraction = word & 1023
        exponent = field - 15 if field else -14
        significand = 1024 + fraction if field else fraction
        parts.append((word >> 15, significand, exponent))
    shared = max((e for _, m, e in parts if m), default=-14)
    aligned = []
    for sign, magnitude, exponent in parts:
        if not magnitude:
            aligned.append(0)
            continue
        divisor = 1 << (shared - exponent)
        integer, remainder = divmod(magnitude << 2, divisor)
        if 2 * remainder > divisor or (2 * remainder == divisor and integer & 1):
            integer += 1
        aligned.append(-integer if sign else integer)
    return aligned, shared - 12


def half_table(values, add):
    """Fig. 11 pair tree; x0 has positive sign in every stored entry."""
    x0, x1, x2, x3 = values
    upper = [add(x0, -x1), add(x0, x1)]
    lower = [add(-x2, -x3), add(-x2, x3), add(x2, -x3), add(x2, x3)]
    return [add(a, b) for a in upper for b in lower]


def lookup(table, key):
    if key & 8:
        return table[key & 7]
    return -table[(~key) & 7]


def key_for(plane, first, available):
    key = 0
    for lane in range(4):
        bit = plane[first + lane] if lane < available else 0
        key = (key << 1) | bit
    return key


def check_group(group, start, length):
    if not start < group.stop <= length:
        raise ValueError("group stops must strictly increase within K")
    if not 1 <= len(group.planes) <= 8 or len(group.alpha) != len(group.planes):
        raise ValueError("a group needs 1..8 planes and one alpha per plane")
    for plane in group.planes:
        if len(plane) != group.stop - start or any(bit not in (0, 1) for bit in plane):
            raise ValueError("each plane needs one 0/1 bit per group element")


def gemv(x, outputs, mode="I"):
    """Compute one output vector. Group boundaries must cover all of K."""
    if mode not in ("F", "I"):
        raise ValueError("mode must be 'F' or 'I'")
    words = [half_bits(value) for value in x]
    add = (lambda a, b: f32(a + b)) if mode == "F" else (lambda a, b: a + b)
    result = []
    for groups in outputs:
        running = 0.0
        start = 0
        for group in groups:
            check_group(group, start, len(words))
            alpha = [f32(a) for a in group.alpha]
            offset = f32(group.z)
            first = start
            while first < group.stop:
                # Intersect the physical K tile [64*j,64*j+64) with this group.
                stop = min(group.stop, (first // 64 + 1) * 64)
                segment = words[first:stop]
                if mode == "I":
                    values, exponent = align(segment)
                else:
                    values, exponent = [decode_half(w) for w in segment], 0
                plane_sums = [0] * len(group.planes)
                x_sum = 0
                for col in range(0, len(values), 4):
                    quad = values[col : col + 4]
                    count = len(quad)
                    table = half_table(quad + [0] * (4 - count), add)
                    x_sum = add(x_sum, table[7])
                    for i, plane in enumerate(group.planes):
                        key = key_for(plane, first - start + col, count)
                        plane_sums[i] = add(plane_sums[i], lookup(table, key))
                for coefficient, subtotal in zip(alpha, plane_sums):
                    restored = f32(math.ldexp(subtotal, exponent))
                    running = f32(running + f32(coefficient * restored))
                x_restored = f32(math.ldexp(x_sum, exponent))
                running = f32(running + f32(offset * x_restored))
                first = stop
            start = group.stop
        if start != len(words):
            raise ValueError("the output channel's groups must cover all of K")
        result.append(running)
    return result


def self_test():
    cases = 0
    # Natural address with MSB=1 stored, and all 16 sign patterns.
    x = [1, -3, 5, 9]
    outputs = []
    expected = []
    for key in range(16):
        plane = [(key >> i) & 1 for i in [3, 2, 1, 0]]
        outputs.append([WeightGroup(4, [plane], [1])])
        expected.append(sum((2 * b - 1) * v for b, v in zip(plane, x)))
    for mode in ("F", "I"):
        assert gemv(x, outputs, mode) == expected
        cases += len(expected)

    # Manual's affine UQ and offset example.
    x = [1, 2, -1, 0.5]
    group = WeightGroup(4, [[0, 1, 0, 1], [0, 0, 1, 1]], [1, 2], 1)
    for mode in ("F", "I"):
        assert gemv(x, [[group]], mode) == [-2]
        cases += 1

    # Different q and z across group / physical tile boundaries; tail length 3.
    x = [(t % 9) - 4 for t in range(67)]
    g0 = WeightGroup(5, [[1, 0, 0, 1, 0]], [-0.5], 1.5)
    k1 = list(range(5, 67))
    g1 = WeightGroup(67, [[t % 2 for t in k1], [int(t % 3 == 0) for t in k1]], [2, -1], -0.5)
    direct = 0
    start = 0
    for g in (g0, g1):
        for t in range(start, g.stop):
            w = g.z + sum(a * (2 * p[t - start] - 1) for a, p in zip(g.alpha, g.planes))
            direct += w * x[t]
        start = g.stop
    for mode in ("F", "I"):
        assert gemv(x, [[g0, g1]], mode) == [direct]
        cases += 1

    # Both signs, tie-to-even directions and smallest FP16 subnormal.
    x = [1, 2**-13, 3 * 2**-13, -3 * 2**-13, -2**-13, 2**-24]
    assert align([half_bits(v) for v in x]) == ([4096, 0, 2, -2, 0, 0], -12)
    assert align([half_bits(2**-24)]) == ([4], -26)
    assert align([half_bits(0.0), half_bits(-0.0)]) == ([0, 0], -26)
    cases += 3
    ones = WeightGroup(4, [[1] * 4], [1])
    assert gemv(x[:4], [[ones]], "F") == [1 + 2**-13]
    assert gemv(x[:4], [[ones]], "I") == [1]
    cases += 2
    # Two equal I-path mantissas in adjacent K tiles carry different exponents.
    x = [1] + [0] * 63 + [0.25]
    assert gemv(x, [[WeightGroup(65, [[1] * 65], [1])]], "I") == [1.25]
    cases += 1
    # FP32 transaction order across groups: prev + (-prev) + 1 is 1.
    first = WeightGroup(1, [[1]], [2**25])
    second = WeightGroup(2, [[1], [1]], [-2**25, 1])
    assert f32(-2**25 + 1) == -2**25
    cases += 1
    for mode in ("F", "I"):
        assert gemv([1, 1], [[first, second]], mode) == [1.0]
        cases += 1
    print(f"{cases} numerical checks passed")


if __name__ == "__main__":
    self_test()
