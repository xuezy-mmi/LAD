"""Check system latency against a small, independent, ordered command replay."""
import random
import unittest
from itertools import product

from config import load_config, override
from core import analyze


def rounded(n, d):
    return (n + d - 1) // d


def replay(cfg):
    """Enumerate actual commands and overlap only adjacent read/compute pairs.

    Uses explicit offset lists and scalar formulas, without calling the
    analytical schedule, class-summarization, traffic or memory routines.
    """
    a, w, m = cfg.arch, cfg.workload, cfg.memory
    k_cap = a.cols * a.mu
    n_cap = a.rows * a.lanes
    boundaries = sorted({0, w.k, *range(k_cap, w.k, k_cap),
                         *range(w.group_size, w.k, w.group_size)})
    previous_command = overlap = total_command = system = 0
    for t0 in range(0, w.tokens, a.token_tile):
        t = min(a.token_tile, w.tokens - t0)
        groups = rounded(t, a.slices)
        for n0 in range(0, w.channels, n_cap):
            n = min(n_cap, w.channels - n0)
            for lo, hi in zip(boundaries, boundaries[1:]):
                k = hi - lo
                keys = rounded(k, a.mu) * n * w.planes
                load_keys = rounded(a.cols * a.rows, a.key_pes_per_cycle)
                last_issue = (groups - 1) * a.issue_interval
                last_retire = (a.generator_latency + a.rows * a.row_hop_latency
                               + a.cols * a.rac_latency)
                command = w.planes * (load_keys + last_issue + 1 + last_retire)
                command += groups + 2  # OFFSET and finish/observation
                if lo == 0:
                    command += groups
                if hi == w.k:
                    command += rounded(t * n, a.output_words_per_cycle)

                load = store = 0
                if m.feed == "dma":
                    read_streams = (t * k * 2, rounded(keys * a.mu, 8),
                                    4 * n * w.planes, 4 * n)
                    read_bursts = sum(rounded(size, m.burst_bytes)
                                      for size in read_streams)
                    burst_cycles = m.burst_latency + rounded(m.burst_bytes, m.bytes_per_cycle)
                    load = read_bursts * burst_cycles
                    if hi == w.k:
                        store = rounded(t * n * 4, m.burst_bytes) * burst_cycles
                elif m.feed == "config":
                    load = rounded(t * k + keys + n * w.planes + n,
                                   m.cfg_words_per_cycle)

                hidden = min(previous_command, load) if m.banks == 2 else 0
                overlap += hidden
                total_command += command
                system += load + command + store - hidden
                previous_command = command
    return total_command, overlap, system


class SystemTests(unittest.TestCase):
    def test_full_tile_transfer_latency(self):
        cfg = load_config()
        for feed, cycles in [("dma", 3278), ("config", 8766), ("resident", 2302)]:
            with self.subTest(feed=feed):
                timing = analyze(override(cfg, "memory.feed", feed))["timing"]
                self.assertEqual(timing["command_cycles"], 2302)
                self.assertEqual(timing["read_compute_overlap_cycles"], 0)
                self.assertEqual(timing["system_cycles"], cycles)

    def test_ordered_prefetch_replay_random_tails(self):
        rng = random.Random(1028)
        for case in range(18):
            cfg = load_config()
            fields = {
                "arch.rows": rng.randint(1, 3), "arch.cols": rng.randint(1, 6),
                "arch.mu": rng.randint(1, 5), "arch.lanes": rng.randint(1, 6),
                "arch.slices": rng.randint(1, 4), "arch.token_tile": rng.randint(1, 7),
                "arch.output_words_per_cycle": rng.randint(1, 7),
                "arch.issue_interval": rng.randint(1, 3),
                "arch.key_pes_per_cycle": rng.randint(1, 5),
                "workload.tokens": rng.randint(4, 20), "workload.k": rng.randint(13, 49),
                "workload.channels": rng.randint(6, 25), "workload.planes": rng.randint(1, 8),
                "workload.group_size": rng.randint(2, 22),
                "memory.burst_bytes": rng.choice([8, 17, 64]),
                "memory.bytes_per_cycle": rng.randint(1, 12),
                "memory.cfg_words_per_cycle": rng.randint(1, 7),
                "memory.burst_latency": rng.randint(0, 7),
            }
            for name, value in fields.items():
                cfg = override(cfg, name, value)
            for feed, banks in product(["dma", "config", "resident"], [1, 2]):
                with self.subTest(case=case, feed=feed, banks=banks):
                    point = override(override(cfg, "memory.feed", feed), "memory.banks", banks)
                    timing = analyze(point)["timing"]
                    actual = (timing["command_cycles"], timing["read_compute_overlap_cycles"],
                              timing["system_cycles"])
                    self.assertEqual(actual, replay(point))

    def test_timeline_and_class_counters_reconstruct_report(self):
        cfg = load_config()
        for name, value in (("workload.tokens", 6), ("workload.k", 19),
                            ("workload.channels", 7), ("workload.group_size", 3),
                            ("arch.token_tile", 4), ("arch.lanes", 2), ("arch.cols", 3)):
            cfg = override(cfg, name, value)
        for feed, banks in product(("dma", "config", "resident"), (1, 2)):
            point = override(override(cfg, "memory.feed", feed), "memory.banks", banks)
            report = analyze(point, trace=True)
            trace = report["schedule"]["trace"]
            timeline = trace["memory_timeline"]
            self.assertEqual(len(timeline), trace["descriptors_total"])
            self.assertEqual(trace["descriptors_shown"], len(timeline))
            hidden = 0
            for i, row in enumerate(timeline):
                load_start, load_end = row["input"]
                start, end = row["command"]
                self.assertLessEqual(load_end, start)
                if i:
                    previous = timeline[i - 1]
                    p0, p1 = previous["command"]
                    self.assertLessEqual(p1, start)
                    hidden += max(0, min(p1, load_end) - max(p0, load_start))
                if row["output_flush"]:
                    flush_start, flush_end = row["output_flush"]
                    self.assertLessEqual(end, flush_start)
                    if i + 1 < len(timeline):
                        other = timeline[i + 1]
                        self.assertLessEqual(flush_end, other["command"][0])
                        self.assertTrue(flush_end <= other["input"][0] or
                                        other["input"][1] <= flush_start)
            self.assertEqual(hidden, report["timing"]["read_compute_overlap_cycles"])
            self.assertEqual((timeline[-1]["output_flush"] or timeline[-1]["command"])[1],
                             report["timing"]["system_cycles"])
            for part, counts in report["activity"].items():
                for name, expected in counts.items():
                    actual = sum(e["command_class"]["count"] * e["activity_per_command"][part][name]
                                 for e in trace["command_classes"])
                    self.assertEqual(actual, expected)

    def test_capacity_boundaries(self):
        cfg = load_config()
        for field, size in (("memory.input_bank_bytes", 7424), ("memory.psum_bytes", 8192)):
            self.assertEqual(analyze(override(cfg, field, size))["timing"]["command_cycles"], 2302)
            with self.assertRaisesRegex(ValueError, f"requires {size} B"):
                analyze(override(cfg, field, size - 1))

    def test_mode_and_interface_sweep(self):
        base = load_config()
        modes = {}
        for mode in ("binary", "bipolar", "bcq"):
            base_mode = override(base, "workload.mode", mode)
            cycles = []
            for words in (1, 2, 8):
                report = analyze(override(base_mode, "arch.output_words_per_cycle", words))
                cycles.append(report["timing"]["system_cycles"])
            self.assertGreater(cycles[0], cycles[1])
            self.assertGreater(cycles[1], cycles[2])
            modes[mode] = report["activity"]
        self.assertEqual(modes["bcq"], modes["bipolar"])
        links = "tables_between_rows"
        self.assertEqual(modes["binary"]["interconnect_bits"][links],
                         2 * modes["bcq"]["interconnect_bits"][links])


if __name__ == "__main__":
    unittest.main()
