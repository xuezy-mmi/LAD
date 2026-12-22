"""Independent descriptor enumeration and timing regressions for the scheduler."""
import unittest
from collections import Counter
from itertools import product
from types import SimpleNamespace

from schedule import analyze_schedule, command_classes, phase_cycles, segment_pattern, table_link_beats


def arch(**changes):
    fields = dict(rows=2, cols=16, mu=4, lanes=32, slices=4, token_tile=32,
                  key_pes_per_cycle=1, issue_interval=1, generator_latency=1,
                  row_hop_latency=1, rac_latency=1, output_words_per_cycle=1)
    return SimpleNamespace(**{**fields, **changes})


def work(**changes):
    fields = dict(tokens=32, channels=64, k=64, group_size=128, planes=4, mode="bcq")
    return SimpleNamespace(**{**fields, **changes})


class ScheduleTests(unittest.TestCase):
    def test_rtl_no_stall_calibration(self):
        for q, measured in [(2, 2184), (4, 2302), (8, 2538)]:
            with self.subTest(q=q):
                result = analyze_schedule(arch(), work(planes=q), trace=True)
                self.assertEqual(result["command_cycles"], measured)
                self.assertEqual(result["tiles"], 1)
                self.assertEqual(result["commands"], 1)
                self.assertEqual(result["phases"], {
                    "clear": 8, "load_keys": 32*q, "issue": 8*q, "drain": 19*q,
                    "offset": 8, "stream": 2048, "finish": 1, "observe_done": 1,
                })
                trace = result["trace"][0]
                self.assertEqual(trace["cycles_per_command"], measured)
                events = trace["events"]
                self.assertEqual(events[0]["start"], 0)
                self.assertEqual(events[-1]["stop"], measured)
                self.assertTrue(all(left["stop"] == right["start"]
                                    for left, right in zip(events, events[1:])))
                issue = next(e for e in events if e["phase"] == "issue")
                drain = next(e for e in events if e["phase"] == "drain")
                self.assertEqual(issue["last_issue_cycle"] + 19, drain["last_retire_cycle"])

    def test_union_grid_against_independent_boundaries(self):
        # Include nondivisible, coprime and coincident boundaries, partial
        # final intervals, and many complete periods of each grid.
        for width, group, k in product([1, 3, 6, 9, 16], [1, 2, 5, 8, 21], range(1, 115)):
            a = arch(mu=1, cols=width)
            w = work(group_size=group, k=k)
            stops = sorted({0, k, *range(0, k, width), *range(0, k, group)})
            expected = [(hi-lo, lo == 0, hi == k) for lo, hi in zip(stops, stops[1:])]
            with self.subTest(width=width, group=group, k=k):
                self.assertEqual(list(segment_pattern(a, w)), expected)
                classes = command_classes(a, w)
                self.assertEqual({(c.k, c.first, c.last): c.count for c in classes},
                                 dict(Counter(expected)))

    def test_small_tails_and_retiming(self):
        # Two T tiles (3+2) and two N tiles (4+3).
        a = arch(rows=2, cols=2, lanes=2, slices=2, token_tile=3, mu=2,
                 issue_interval=3, rac_latency=2, generator_latency=2,
                 row_hop_latency=3, output_words_per_cycle=3, key_pes_per_cycle=3)
        w = work(tokens=5, channels=7, k=8, group_size=3, planes=2)
        res = analyze_schedule(a, w, trace=True)
        self.assertEqual(res["tiles"], 4)
        self.assertEqual(res["commands"], 16)
        # K segments 3,1,2,2. Physical geometry stays fixed across all tails.
        self.assertEqual(list(segment_pattern(a, w)), [
            (3, True, False), (1, False, False), (2, False, False), (2, False, True)])
        self.assertEqual(res["phases"]["load_keys"], 16 * 2 * 2)
        self.assertEqual(res["phases"]["drain"], 16 * 2 * (2 + 2*3 + 2*2))
        self.assertEqual(res["phases"]["issue"], 2 * 4 * 2 * (4 + 1))
        self.assertEqual(res["phases"]["clear"], 2 * (2 + 1))
        self.assertEqual(res["phases"]["offset"], 4 * 2 * (2 + 1))
        # Independent 3-wide stream per tile, never merge words across tiles.
        self.assertEqual(res["phases"]["stream"], 4 + 3 + 3 + 2)
        for entry in res["trace"]:
            last_issue = next(e for e in entry["events"] if e["phase"] == "issue")
            self.assertIn(last_issue["last_group_tokens"], (1, 2))

    def test_serialized_lut_links(self):
        a = arch(variant="I", table_link_bits_per_cycle=128)
        for mode, beats, command_cycles in (("binary", 2, 2338), ("bcq", 1, 2302)):
            with self.subTest(mode=mode):
                w = work(mode=mode)
                res = analyze_schedule(a, w, trace=True)
                self.assertEqual(table_link_beats(a, w), beats)
                self.assertEqual(res["command_cycles"], command_cycles)
                self.assertEqual(res["phases"]["drain"], 4 * (19 + 2*(beats-1)))
                issue = next(e for e in res["trace"][0]["events"] if e["phase"] == "issue")
                self.assertEqual(issue["group_interval"], beats)
                self.assertEqual(issue["table_link_beats"], beats)
                self.assertEqual(issue["stop"] - issue["start"], 1 + 7*beats)

    def test_first_and_last_controls(self):
        a, w = arch(), work(k=130)
        commands = command_classes(a, w)
        self.assertEqual([(c.k, c.first, c.last) for c in commands],
                         [(64, True, False), (64, False, False), (2, False, True)])
        for cls in commands:
            p = phase_cycles(a, w, cls)
            self.assertEqual(int(p["clear"] > 0), int(cls.first))
            self.assertEqual(int(p["stream"] > 0), int(cls.last))

    def test_zero_k_and_large_compression(self):
        result = analyze_schedule(arch(), work(k=0))
        self.assertEqual(result["command_cycles"], 8 + 2048 + 2)
        large = work(k=1_000_000_003, group_size=37, channels=4097, tokens=4097)
        classes = command_classes(arch(), large)
        self.assertLess(len(classes), 300)
        tiles = ((large.tokens + 31)//32) * ((large.channels + 63)//64)
        self.assertEqual(sum(c.k*c.count for c in classes), large.k * tiles)
        self.assertEqual(sum(c.tokens*c.channels*c.k*c.count for c in classes),
                         large.tokens * large.channels * large.k)


if __name__ == "__main__":
    unittest.main()
