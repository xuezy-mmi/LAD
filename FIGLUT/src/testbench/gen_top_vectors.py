#!/usr/bin/env python3
"""Produce text transactions for tb_figlut_top using the project numeric oracle."""
import argparse
import random
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figlut_ref import WeightGroup, gemv, half_bits, key_for


def fp32_word(x):
    return int.from_bytes(struct.pack(">f", x), "big")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for opt, default in (("rows", 2), ("cols", 16), ("lanes", 32),
                         ("slices", 4), ("max-tokens", 32)):
        ap.add_argument("--" + opt, type=int, default=default)
    ap.add_argument("--mode", choices=["F", "I"], required=True)
    ap.add_argument("--benchmark", action="store_true",
                    help="T=32, N=64, K=64 single-tile Q2/Q4/Q8 workload")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    dims = (args.rows, args.cols, args.lanes, args.slices, args.max_tokens)
    if any(v < 1 for v in dims) or args.cols > 16:
        ap.error("positive dimensions and COLS <= 16 required by the 64-K oracle profile")
    width, channels = 4 * args.cols, args.rows * args.lanes
    if args.benchmark and (width < 64 or channels < 64 or args.max_tokens < 32):
        ap.error("the benchmark requires COLS=16, ROWS*LANES>=64, MAX_TOKENS>=32")
    rng = random.Random(3951)
    commands = writes = expected = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii") as stream:
        def emit(*fields):
            assert len(fields) <= 9 and all(0 <= n < 2**32 for n in fields)
            print(" ".join(format(n, "x") for n in (*fields, *[0]*(9-len(fields)))),
                  file=stream)

        # Numeric tags, one fixed-size record per line. See tb_figlut_top.
        emit(0, *dims, int(args.mode == "I"), int(args.benchmark))
        emit(1)

        def cfg(bank, kind, addr, word):
            nonlocal writes
            emit(2, bank, kind, addr, word)
            writes += 1

        def workload(parts, capacity_n, tokens, special=None, abandon=False):
            """parts contains (segment length, q); each segment is a quantization group."""
            nonlocal commands, expected
            xs = [[] for _ in range(tokens)]
            outputs = [[] for _ in range(capacity_n)]
            stop = 0
            for part, (length, q) in enumerate(parts):
                bank = commands % 2
                stop += length
                for t in range(tokens):
                    if special == "order":
                        seg = [1.0] * length
                    elif special == "round":
                        values = [1, 2**-13, 3*2**-13, -3*2**-13,
                                  -2**-13, 2**-24, -2**-24, -0.0]
                        seg = [values[(t + j) % len(values)] for j in range(length)]
                    elif special == "subnormal":
                        seg = [(-1 if j & 1 else 1)*(j+1)*2**-24 for j in range(length)]
                    else:
                        seg = [rng.choice([-1, 1])*rng.randrange(1, 1000)*2.0**rng.randint(-13, -2)
                               for _ in range(length)]
                    xs[t].extend(seg)
                    for j, v in enumerate(seg):
                        cfg(bank, 0, t*width + j, half_bits(v))
                for n in range(capacity_n):
                    planes = []
                    alpha = []
                    for p in range(q):
                        bits = [rng.randrange(2) for _ in range(length)]
                        if special in ("order", "round", "subnormal"):
                            bits = [1]*length
                        val = rng.choice([-1, 1])*(0.14159265 + 0.125*(p+1) + n/257.0)
                        if special == "order":
                            val = 2**25 if part == 0 else (-2**25 if p == 0 else 1)
                        elif special in ("round", "subnormal"):
                            val = 1
                        alpha.append(val)
                        cfg(bank, 2, p*channels+n, fp32_word(val))
                        for c in range((length+3)//4):
                            key = key_for(bits, 4*c, min(4, length-4*c))
                            cfg(bank, 1, (p*channels+n)*args.cols+c, key)
                        planes.append(bits)
                    z = 0 if special in ("order", "round", "subnormal") else (-1)**n*(n+1)/31.0
                    cfg(bank, 3, n, fp32_word(z))
                    outputs[n].append(WeightGroup(stop, planes, alpha, z))
                if part == 1 and special == "order":
                    # Reject changed N and retry the original continuation unchanged.
                    emit(4, bank, 0, 1, tokens, capacity_n+1, length, q, 1)
                    commands += 1
                last = part == len(parts)-1 and not abandon
                if last:
                    for t, row in enumerate(xs):
                        for n, value in enumerate(gemv(row, outputs, args.mode)):
                            emit(3, t, n, fp32_word(value))
                            expected += 1
                emit(4, bank, int(part == 0), int(last), tokens, capacity_n, length, q, 0)
                commands += 1

        if args.benchmark:
            for q in (2, 4, 8):
                rng.seed(3951)
                workload([(64, q)], 64, 32)
        else:
            # Full geometry active and multiple tokens in flight, followed by width/shape tails.
            workload([(width, 4)], channels, min(args.max_tokens, max(2, args.slices+1)))
            for q in range(1, 9):
                length = min(width, [1, 2, 3, 4, 5, 6, 7, width][q-1])
                workload([(length, q)], min(channels, max(2, args.lanes+1)),
                         min(args.max_tokens, 2))
            workload([(width, 2), (min(3, width), 7)], min(channels, 3),
                     min(args.max_tokens, 2))
            workload([(1, 1), (1, 2)], 1, 1, "order")
            workload([(min(8, width), 1)], 1, min(args.max_tokens, 2), "round")
            workload([(min(4, width), 1)], 1, 1, "subnormal")
            # Reset while a valid continuation is outstanding, then start a fresh job.
            workload([(1, 1)], 1, 1, abandon=True)
            emit(1)
            emit(4, 0, 1, 1, 0, 1, 1, 1, 0)
            emit(4, 0, 1, 1, 1, 0, 1, 1, 0)
            emit(3, 0, 0, 0)
            emit(4, 0, 1, 1, 1, 1, 0, 1, 0)
            expected += 1
            commands += 3
            for length, q in ((1, 0), (1, 9), (width+1, 1)):
                emit(4, 0, 1, 1, 1, 1, length, q, 1)
                commands += 1
            workload([(1, 1)], 1, 1)
        emit(5)
    print(f"generated {args.mode} {dims}: commands={commands}, config={writes}, "
          f"golden_outputs={expected}, seed=3951")


if __name__ == "__main__":
    main()
