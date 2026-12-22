"""Numerical regression of the three weight mappings and their LUT profiles."""

import itertools
from pathlib import Path
import sys
import unittest

# Allow discovery from src/sim and invocation as sim.test_encoding from src.
if __package__:
    from . import encoding as enc
else:
    import encoding as enc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figlut_ref


class EncodingTests(unittest.TestCase):
    def test_affine_exact_for_all_1_to_8_bit_integer_codes(self):
        for q, signed in itertools.product(range(1, 9), (True, False)):
            lower = -(1 << (q - 1)) if signed else 0
            codes = list(range(lower, lower + (1 << q)))
            zp = codes[len(codes) // 3]
            x = [(-1) ** i * (i % 13) for i in range(len(codes))]
            expected_w = [0.25 * (t - zp) for t in codes]
            dense = sum(a * w for a, w in zip(x, expected_w))
            for mode in enc.MODES:
                with self.subTest(q=q, signed=signed, mode=mode):
                    e = enc.encode_affine(codes, q, scale=0.25, zero_point=zp,
                                          signed=signed, mode=mode)
                    self.assertEqual(e.decode(), expected_w)
                    self.assertEqual(enc.lookup_dot(x, e), dense)

    def test_signed_recoding_changes_physical_sign_plane_only(self):
        args = {"q": 3, "signed": True, "scale": 0.5, "zero_point": 1}
        codes = list(range(-4, 4))
        raw = enc.encode_affine(codes, mode="bipolar", **args)
        bcq = enc.encode_affine(codes, mode="bcq", **args)
        self.assertEqual(raw.planes[:-1], bcq.planes[:-1])
        self.assertEqual(tuple(1 - b for b in raw.planes[-1]), bcq.planes[-1])
        self.assertEqual((raw.alpha[-1], bcq.alpha[-1]), (-1, 1))
        self.assertEqual(raw.offset, bcq.offset)
        self.assertEqual(raw.decode(), bcq.decode())

    def test_all_lut_keys_and_figure_11_generator_counts(self):
        x = [2, -3, 5, 7, -11, 13, 17]
        for mu in range(1, 8):
            for mode in enc.MODES:
                with self.subTest(mu=mu, mode=mode):
                    p = enc.mapping_profile(mode, mu)
                    t = enc.build_table(x[:mu], mode)
                    self.assertEqual(p.entries, len(t))
                    for key in range(1 << mu):
                        bits = [(key >> j) & 1 for j in reversed(range(mu))]
                        w = bits if mode == "binary" else [2 * b - 1 for b in bits]
                        self.assertEqual(enc.read_table(t, key, mode),
                                         sum(a * b for a, b in zip(x, w)))
        self.assertEqual(enc.mapping_profile("bcq", 4), enc.MappingProfile(8, 14, True, 2))
        self.assertEqual(enc.mapping_profile("binary", 4), enc.MappingProfile(16, 11, False, 2))

    def test_native_bcq_nearest_and_duplicate_codebook_ties(self):
        native = enc.native_bcq([[-1, 1, -1, 1], [-1, -1, 1, 1]], [0.25, 1.5], 0.75)
        self.assertEqual(native.decode(), [-1.0, -0.5, 2.0, 2.5])
        self.assertEqual(enc.recode_bcq(native.decode(), native.alpha, native.offset), native)
        between = enc.recode_bcq([-1.5, 0.0, 1.5], [1, 1])
        self.assertEqual(between.planes, ((0, 1, 1), (0, 0, 1)))
        self.assertEqual(between.decode(), [-2.0, 0.0, 2.0])
        midpoint = enc.recode_bcq([1.25], [0.25, 1], 0.5)
        self.assertEqual(midpoint.decode(), [1.25])

    def test_lookup_dot_honors_group_and_physical_tile_boundaries_against_rtl_oracle(self):
        # Binary-exact inputs let the real-arithmetic small oracle and both RTL
        # profiles agree even across the FP32 reduction boundary at K=64.
        x = [(-1) ** j * (j % 7) / 2 for j in range(71)]
        t = [j % 16 - 8 for j in range(71)]
        for mapping in ("bipolar", "bcq"):
            groups = []
            expected = 0.0
            for start, stop, s, z in ((0, 5, 0.5, 1), (5, 71, 0.25, -1)):
                e = enc.encode_affine(t[start:stop], 4, scale=s, zero_point=z,
                                      signed=True, mode=mapping)
                groups.append(figlut_ref.WeightGroup(stop, e.planes, e.alpha, e.offset))
                expected += enc.lookup_dot(x[start:stop], e)
            for arithmetic in ("I", "F"):
                self.assertEqual(figlut_ref.gemv(x, [groups], arithmetic), [expected])
        native = enc.native_bcq([[-1, 1, 1, -1], [-1, -1, 1, 1]], [0.125, 0.75], -0.25)
        group = figlut_ref.WeightGroup(4, native.planes, native.alpha, native.offset)
        for arithmetic in ("I", "F"):
            self.assertEqual(figlut_ref.gemv(x[:4], [[group]], arithmetic),
                             [enc.lookup_dot(x[:4], native)])

    def test_reject_invalid_configurations_or_codes(self):
        cases = [
            lambda: enc.mapping_profile("unknown", 2),
            lambda: enc.mapping_profile("binary", 0),
            lambda: enc.encode_affine([], 3),
            lambda: enc.encode_affine([8], 3),
            lambda: enc.encode_affine([-5], 3, signed=True),
            lambda: enc.encode_affine([0], 9),
            lambda: enc.encode_affine([0], 2, scale=float("nan")),
            lambda: enc.native_bcq([[0]], [1]),
            lambda: enc.native_bcq([[1], [1, -1]], [1, 1]),
            lambda: enc.native_bcq([[1], [1]], [1]),
            lambda: enc.recode_bcq([], [1]),
            lambda: enc.recode_bcq([1.0], []),
            lambda: enc.read_table([1, 2], 2, "binary"),
            lambda: enc.lookup_dot([1, 2], enc.native_bcq([[1]], [1])),
        ]
        for case in cases:
            with self.assertRaises(ValueError):
                case()

    def test_demo(self):
        self.assertEqual(enc.verify_demo()["dense_dot"], -0.25)


if __name__ == "__main__":
    unittest.main()

