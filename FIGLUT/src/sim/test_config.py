"""The checked-in baseline and partial JSON/CLI configurations share one schema."""

from dataclasses import asdict, FrozenInstanceError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from config import Architecture, Configuration, Memory, Workload, load_config, override


class ConfigurationTests(unittest.TestCase):
    def read_json(self, contents):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "point.json"
            path.write_text(contents, encoding="utf-8")
            return load_config(path)

    def test_baseline_serializes_all_defaults(self):
        path = Path(__file__).with_name("baseline.json")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), asdict(Configuration()))
        self.assertEqual(load_config(path), load_config())

    def test_partial_json_and_immutable_sweep_override(self):
        cfg = self.read_json('{"arch":{"clock_mhz":87.5},"workload":{"k":7}}')
        changed = override(cfg, "arch.variant", "F")
        self.assertEqual(cfg.arch.clock_mhz, 87.5)
        self.assertEqual(cfg.workload.k, 7)
        self.assertEqual(cfg.arch.variant, "I")
        self.assertEqual(changed.arch.variant, "F")
        self.assertEqual(changed.memory, Memory())
        with self.assertRaises(FrozenInstanceError):
            cfg.workload.k = 0

    def test_invalid_shapes_types_or_mistyped_fields(self):
        for partial in ['[]', '{"shape":{}}', '{"arch":[]}', '{"arch":{"row":1}}',
                        '{"arch":{"mu":false}}', '{"workload":{"planes":3.0}}',
                        '{"workload":{"mode":"bc"}}', '{"arch":{"clock_mhz":1e500}}',
                        '{"memory":{"banks":1,"banks":2}}']:
            with self.subTest(partial=partial), self.assertRaises(ValueError):
                self.read_json(partial)
        for name, value in [("arch.mu", 17), ("arch.mu", 0), ("workload.planes", 9),
                            ("memory.burst_latency", -1), ("memory.banks", 3),
                            ("memory.feed", "dram"), ("unknown.str", 3),
                            ("arch.lanes", "16"), ("lanes", 1), ("arch.a.b", 1)]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                override(Configuration(), name, value)

    def test_optional_bandwidth_and_scratchpad_limits(self):
        for key in ("arch.table_link_bits_per_cycle", "memory.input_bank_bytes", "memory.psum_bytes"):
            section, name = key.split(".")
            self.assertEqual(getattr(getattr(Configuration(), section), name), 0)
            self.assertEqual(getattr(getattr(override(Configuration(), key, 64), section), name), 64)
            for bad in (False, -1, 2.5):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValueError):
                    override(Configuration(), key, bad)

    def test_nonintegral_ratio_permitted_and_boundary_cases(self):
        self.assertEqual(Memory(burst_bytes=17, bytes_per_cycle=5).bytes_per_cycle, 5)
        self.assertEqual(Architecture(mu=1).mu, 1)
        self.assertEqual(Architecture(mu=16).mu, 16)
        self.assertEqual(Workload(planes=8).planes, 8)
        with self.assertRaises(ValueError):
            Configuration(arch={})


if __name__ == "__main__":
    unittest.main()

