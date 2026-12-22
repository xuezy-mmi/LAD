"""FIGLUT weight formats and a small, real-arithmetic oracle for one weight group.

Physical plane bits are 0/1 in all formats. Plane 0 is least significant for
uniform integers. A LUT key's high bit corresponds to the first K position.
The analytical simulator can call mapping_profile without materializing LUTs.
The repository's src/figlut_ref.py provides the FP16/FP32 and prealignment
rounding contract of the reproduced FIGLUT-F/I when comparing actual RTL.
"""

from dataclasses import dataclass
from functools import lru_cache
import math


MODES = ("binary", "bipolar", "bcq")


def _check_mu(mu):
    if type(mu) is not int or mu < 1:
        raise ValueError("mu must be a positive integer")


@lru_cache(maxsize=None)
def _signed_tree_adds(size, half):
    if size == 1:
        return 0
    left = (size + 1) // 2
    right = size - left
    return (_signed_tree_adds(left, half) + _signed_tree_adds(right, False)
            + (1 << (size - int(half))))


@dataclass(frozen=True)
class MappingProfile:
    entries: int
    generator_adds: int
    uses_symmetry: bool
    depth: int


@lru_cache(maxsize=None)
def mapping_profile(mode, mu):
    """Static per-generator costs. Wires, sign flips and MUXes are not additions.

    binary: zero and singleton entries are wires. Each other subset is the
    sum of nonempty left/right sub-subsets at their smallest enclosing node.
    signed: split in two recursively, form half the left sums and all right
    sums, and combine each useful pair. At mu=4 this gives 2+4+8 adders.
    'depth' counts levels of adders, with independent nodes in parallel.
    """
    _check_mu(mu)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    depth = (mu - 1).bit_length()
    if mode == "binary":
        entries = 1 << mu
        return MappingProfile(entries, entries - mu - 1, False, depth)
    return MappingProfile(1 << (mu - 1), _signed_tree_adds(mu, True), True, depth)


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must contain finite numbers")
    return float(value)


def _check_q(q):
    if type(q) is not int or not 1 <= q <= 8:
        raise ValueError("weight precision q must be an integer in [1, 8]")


def _checked_coefficients(coefficients):
    result = tuple(_finite(a, "alpha") for a in coefficients)
    _check_q(len(result))
    return result


@dataclass(frozen=True)
class EncodedGroup:
    """One output channel and K group, with one physical bit per K per plane."""

    mode: str
    planes: tuple
    alpha: tuple
    offset: float

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        alpha = _checked_coefficients(self.alpha)
        planes = tuple(tuple(plane) for plane in self.planes)
        if len(planes) != len(alpha) or not planes[0]:
            raise ValueError("provide one nonempty physical plane per alpha")
        if any(len(plane) != len(planes[0]) for plane in planes):
            raise ValueError("planes must span the same K")
        if any(type(b) is not int or b not in (0, 1) for plane in planes for b in plane):
            raise ValueError("physical plane bits must be integers 0 or 1")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "planes", planes)
        object.__setattr__(self, "offset", _finite(self.offset, "offset"))

    def decode(self):
        """Return represented weights in K order, for comparison with dense GEMV."""
        def symbol(bit):
            return bit if self.mode == "binary" else 2 * bit - 1

        return [self.offset + sum(a * symbol(bit) for a, bit in zip(self.alpha, column))
                for column in zip(*self.planes)]


def _bit_planes(words, q):
    return tuple(tuple((word >> i) & 1 for word in words) for i in range(q))


def encode_affine(codes, q, *, scale=1.0, zero_point=0, signed=False, mode="bcq"):
    """Exactly factor W = scale * (t - zero_point) in real arithmetic.

    signed=True accepts signed integer values. Binary and plain bipolar use
    raw two's-complement bit planes with a negative MSB coefficient. In bcq
    mode, recode signed t to the ordered unsigned code u=t+2**(q-1), flipping
    the sign plane and translating the zero point. Then map bit d to 2*d-1,
    halve its coefficient and fold its constant contribution into the offset.
    """
    _check_q(q)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if type(signed) is not bool:
        raise ValueError("signed must be a boolean")
    if type(zero_point) is not int:
        raise ValueError("the affine zero point must be an integer")
    scale = _finite(scale, "scale")
    if scale <= 0:
        raise ValueError("the affine quantization scale must be positive")
    bias = 1 << (q - 1) if signed else 0
    minimum, maximum = -bias, (1 << q) - bias - 1
    words = tuple(codes)
    if not words or any(type(t) is not int or not minimum <= t <= maximum for t in words):
        raise ValueError(f"codes must be nonempty integers in [{minimum}, {maximum}]")

    significance = [1 << i for i in range(q)]
    if signed and mode == "bcq":
        words = [t + bias for t in words]
        zero_point += bias
    elif signed:
        significance[-1] *= -1
        words = [t & ((1 << q) - 1) for t in words]

    alpha = [scale * s for s in significance]
    offset = -scale * zero_point
    if mode != "binary":
        alpha = [a * 0.5 for a in alpha]
        offset += sum(alpha)
    return EncodedGroup(mode, _bit_planes(words, q), alpha, offset)


def native_bcq(sign_planes, alpha, offset=0.0):
    """Load already-quantized Eq. (3) BCQ planes (-1/+1), independent alpha and z."""
    bits = []
    for plane in sign_planes:
        plane = tuple(plane)
        if any(type(s) is not int or s not in (-1, 1) for s in plane):
            raise ValueError("native BCQ planes must use signs -1 and +1")
        bits.append(tuple((s + 1) // 2 for s in plane))
    return EncodedGroup("bcq", bits, alpha, offset)


def recode_bcq(weights, alpha, offset=0.0):
    """Encode real targets onto a supplied signed BCQ codebook (offline).

    Exhaustively choose the q-bit word minimizing absolute reconstruction error.
    Equal distances choose the lowest unsigned word. This routine fixes alpha
    and z; offline learning of those coefficients is a separate operation.
    This may introduce quantization error; use encode_affine for exact uniform
    recoding, or native_bcq to preserve given model weights and physical codes.
    """
    alpha = _checked_coefficients(alpha)
    offset = _finite(offset, "offset")
    q = len(alpha)
    codebook = [offset + sum(a * (2 * ((word >> i) & 1) - 1) for i, a in enumerate(alpha))
                for word in range(1 << q)]
    targets = [_finite(w, "weights") for w in weights]
    words = [min(range(len(codebook)), key=lambda i: abs(codebook[i] - target))
             for target in targets]
    return EncodedGroup("bcq", _bit_planes(words, q), alpha, offset)


def _binary_sums(values):
    if len(values) == 1:
        return [0, values[0]]
    split = (len(values) + 1) // 2
    left = _binary_sums(values[:split])
    right = _binary_sums(values[split:])
    # A zero key passes through the opposite entry, as a wire in the generator.
    result = list(right)
    for l in left[1:]:
        result.append(l)
        result.extend(l + r for r in right[1:])
    return result


def _signed_sums(values, half):
    if len(values) == 1:
        return [values[0]] if half else [-values[0], values[0]]
    split = (len(values) + 1) // 2
    left = _signed_sums(values[:split], half)
    right = _signed_sums(values[split:], False)
    return [l + r for l in left for r in right]


def build_table(values, mode):
    values = tuple(values)
    _check_mu(len(values))
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return _binary_sums(values) if mode == "binary" else _signed_sums(values, True)


def read_table(table, key, mode):
    """For a signed table, store MSB=1. Complement, then negate for MSB=0."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    entries = len(table)
    if not entries or entries & (entries - 1) or (mode == "binary" and entries == 1):
        raise ValueError("invalid table depth")
    if type(key) is not int or not 0 <= key < entries * (1 if mode == "binary" else 2):
        raise ValueError("key is outside the LUT domain")
    if mode == "binary":
        return table[key]
    mask = entries - 1
    return table[key & mask] if key & entries else -table[(~key) & mask]


def lookup_dot(activations, encoded, mu=4):
    """Evaluate a group via LUT reads, followed by one scale per plane and z*sum(x)."""
    _check_mu(mu)
    x = tuple(_finite(v, "activations") for v in activations)
    if len(x) != len(encoded.planes[0]):
        raise ValueError("activation and weight K dimensions must match")
    totals = [0.0] * len(encoded.alpha)
    for start in range(0, len(x), mu):
        block = x[start:start + mu]
        table = build_table(block + (0.0,) * (mu - len(block)), encoded.mode)
        for i, plane in enumerate(encoded.planes):
            key = 0
            for bit in plane[start:start + mu]:
                key = (key << 1) | bit
            key <<= mu - len(block)
            totals[i] += read_table(table, key, encoded.mode)
    return sum(a * s for a, s in zip(encoded.alpha, totals)) + encoded.offset * sum(x)


def verify_demo():
    """A reproducible signed INT3 comparison including a partial final table."""
    x = [1, -2, 3, 0.5, 4, -1, 2]
    codes = [-4, -3, -1, 0, 1, 2, 3]
    expected = sum(a * (0.5 * (t - 1)) for a, t in zip(x, codes))
    modes = {}
    for mode in MODES:
        encoded = encode_affine(codes, 3, scale=0.5, zero_point=1, signed=True, mode=mode)
        dot = lookup_dot(x, encoded)
        if dot != expected:
            raise AssertionError(f"{mode} yielded {dot}, expected {expected}")
        modes[mode] = {"dot": dot, "alpha": encoded.alpha, "offset": encoded.offset,
                       "msb_plane": encoded.planes[-1], "lut_entries": mapping_profile(mode, 4).entries}
    native = native_bcq([[-1, 1, -1, 1], [-1, -1, 1, 1]], [0.25, 1.5], 0.75)
    from_codebook = recode_bcq(native.decode(), native.alpha, native.offset)
    native_dot = lookup_dot(x[:4], native)
    if from_codebook != native or native_dot != sum(a * b for a, b in zip(x, native.decode())):
        raise AssertionError("independent-alpha BCQ check failed")
    return {"signed_codes": codes, "activations": x, "dense_dot": expected, "modes": modes,
            "native_bcq": {"alpha": native.alpha, "offset": native.offset,
                           "decoded": native.decode(), "dot": native_dot}}

