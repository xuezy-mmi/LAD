"""Finite binary test inputs, generated independently of the RTL."""
import math
import random
import struct
import sys

def f32(w):
    return struct.unpack('>f', w.to_bytes(4, 'big'))[0]

def word(x):
    try:
        bits = int.from_bytes(struct.pack('>f', x), 'big')
    except OverflowError:
        bits = (int(x < 0) << 31) | 0x7f800000
    return 0 if bits & 0x7fffffff == 0 else bits

rng = random.Random(236)
boundary = [0, 0x80000000, 1, 2, 0x7fffff, 0x800000, 0x800001, 0x3f000000,
            0x3f800000, 0x3f800001, 0x4b800000, 0x33800000, 0x7f7fffff, 0xff7fffff]

def pairs():
    for a in boundary:
        for b in boundary:
            yield a, b
    for _ in range(2500):
        yield rng.randrange(0x7f800000) | rng.getrandbits(1)<<31, rng.randrange(0x7f800000) | rng.getrandbits(1)<<31
    for _ in range(1200):
        a = rng.randrange(0x00800000,0x7f000000)
        yield a, 0x80000000 | (a + rng.randint(-3,3))

with open(sys.argv[1], 'w', encoding='ascii') as dst:
    for a, b in pairs():
        for op, val in enumerate((f32(a) + f32(b), f32(a) * f32(b))):
            print(f'{op:x} {a:08x} {b:08x} {word(val):08x}', file=dst)
    for i in range(2000):
        h = rng.getrandbits(16)
        if (h >> 10) & 31 == 31:
            continue
        val = struct.unpack('>e', h.to_bytes(2,'big'))[0]
        e = max(-14, ((h >> 10) & 31) - 15)
        shared = rng.randint(e,15)
        print(f'2 {h:x} 0 {word(val):x}', file=dst)
        print(f'3 {h:x} {shared & 255:x} {round(math.ldexp(val,12-shared)) & 0x3fff:x}', file=dst)
        n = rng.randint(-(1<<31),(1<<31)-1)
        scale = rng.randint(-126,32)
        print(f'4 {n & 0xffffffff:x} {scale & 255:x} {word(math.ldexp(n,scale)):x}', file=dst)

    # Inspect exponents for all finite half encodings, including both signed zeros.
    for h in range(1 << 16):
        fraction_field = (h >> 10) & 31
        if fraction_field < 31:
            expected_exp = max(fraction_field - 15, -14)
            print(f'5 {h:x} 0 {expected_exp & 255:x}', file=dst)

    # Explicit integer rounding crossovers, signed minimum and scale boundaries.
    for n in [0, 1, -1, (1 << 31) - 1, -(1 << 31),
              (1 << 24) - 1, (1 << 24) + 1, (1 << 24) + 3,
              -((1 << 24) + 1), -((1 << 24) + 3)]:
        for scale in [-128, -127, -126, -26, -12, 0, 96, 127]:
            expect = word(math.ldexp(n, scale))
            print(f'4 {n & 0xffffffff:x} {scale & 255:x} {expect:x}', file=dst)

    # Hit every binary16 exponent distance and both tie directions for each sign.
    for field in range(31):
        for mantissa in [0, 1, 2, 3, 255, 511, 512, 513, 1022, 1023]:
            for sign in (0, 1):
                h = (sign << 15) | (field << 10) | mantissa
                value = struct.unpack('>e', h.to_bytes(2, 'big'))[0]
                print(f'2 {h:x} 0 {word(value):x}', file=dst)
                for shared in range(max(-14, field - 15), 16):
                    expected = round(math.ldexp(value, 12 - shared)) & 0x3fff
                    print(f'3 {h:x} {shared & 255:x} {expected:x}', file=dst)
