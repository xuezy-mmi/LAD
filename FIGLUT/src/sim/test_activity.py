"""Hand-checkable descriptor and full RTL fixture regressions."""
import unittest
from types import SimpleNamespace

from activity import aggregate_activity, datapath_widths, descriptor_activity


def arch(rows=2, cols=3, lanes=2, slices=2, mu=4, variant="I"):
    return SimpleNamespace(rows=rows, cols=cols, lanes=lanes, slices=slices,
                           mu=mu, variant=variant)


def workload(planes=2, mode="bcq"):
    return SimpleNamespace(planes=planes, mode=mode)


class ActivityTests(unittest.TestCase):
    def test_rtl_benchmark_payload(self):
        hardware = arch(cols=16, lanes=32, slices=4)
        for planes, expected_writes in [(2, 4288), (4, 6464), (8, 10816)]:
            with self.subTest(planes=planes):
                counts = descriptor_activity(hardware, workload(planes),
                                             32, 64, 64, True, True)
                self.assertEqual(counts["cfg_writes"]["total"], expected_writes)
                self.assertEqual(counts["dram_bytes"]["read"], 4352 + 768 * planes)
                self.assertEqual(counts["dram_bytes"]["write"], 8192)
                ops = counts["operations"]
                self.assertEqual(ops["rac_lookups_issued"], 32768 * planes)
                self.assertEqual(ops["rac_lookups_issued"], ops["rac_lookups_useful"])
                self.assertEqual(ops["rac_slots"], ops["rac_lookups_useful"])
                self.assertEqual(ops["lut_generator_adds"], 14 * 512 * planes)

    def test_all_three_tails_in_one_command(self):
        # Three actual tokens occupy four slice slots. Three channels occupy
        # four lanes. Only col0 out of 3 cols carries live K data (3 inputs).
        report = descriptor_activity(arch(), workload(), 3, 3, 3, True, True)
        self.assertEqual(report["cfg_writes"], dict(act=9, keys=6, alpha=6, z=3,
                                                    total=24))
        self.assertEqual(report["dram_bytes"], dict(act=18, keys=3, alpha=24,
                                                     z=12, output=36, read=57, write=36))
        ops = report["operations"]
        for name, value in {
            "dense_equivalent_macs": 27, "prealign_values": 18,
            "lut_builds": 18, "lut_builds_with_valid_k": 6,
            "lut_entries_generated": 144, "lut_generator_adds": 252,
            "rac_lookups_useful": 18, "rac_lookups_issued": 72, "rac_slots": 96,
            "xsum_column_adds": 36, "plane_scale_multiplies": 18,
            "offset_scale_multiplies": 9, "psum_fp32_adds": 27,
        }.items():
            self.assertEqual(ops[name], value, name)
        buffers = report["tile_buffer"]
        self.assertEqual(buffers["key_vector_reads"], 4)
        self.assertEqual(buffers["zero_key_vectors_injected"], 8)
        self.assertEqual(buffers["act_row_reads"], 6)
        self.assertEqual(buffers["act_read_bits"], 6 * 12 * 16)
        self.assertEqual(buffers["key_read_bits"], 4 * 2 * 4)
        links = report["interconnect_bits"]
        self.assertEqual(links["tables_between_rows"], 18 * 8 * 16)
        self.assertEqual(links["key_broadcast_source"], 12 * 2 * 4)
        self.assertEqual(links["key_broadcast_delivered"], 2 * links["key_broadcast_source"])
        self.assertEqual(links["lane_psums_between_cols"], 6 * 2 * 2 * 2 * 20)
        local = report["local_storage"]
        self.assertEqual(local["pe_table_captures"], 36)
        self.assertEqual(local["offset_sum_word_writes"], 3)
        self.assertEqual(local["psum_clear_words"], 16)
        self.assertEqual(local["psum_output_word_reads"], 9)

    def test_binary_subset_and_float_datapaths(self):
        maps = [descriptor_activity(arch(variant="F"), workload(mode=m), 1, 1, 1,
                                    True, True) for m in ["binary", "bipolar", "bcq"]]
        binary, bipolar, bcq = maps
        self.assertEqual(bipolar, bcq)
        builds = binary["operations"]["lut_builds"]
        self.assertEqual(binary["operations"]["lut_generator_adds"], 11 * builds)
        self.assertEqual(binary["operations"]["lut_entries_generated"], 16 * builds)
        self.assertEqual(binary["operations"]["fp16_to_fp32_values"], 2)
        self.assertEqual(binary["operations"]["prealign_values"], 0)
        self.assertEqual(binary["interconnect_bits"]["generator_to_first_row"],
                         2 * bipolar["interconnect_bits"]["generator_to_first_row"])
        self.assertEqual(binary["operations"]["half_table_sign_select_uses"], 0)
        self.assertEqual(bipolar["operations"]["half_table_sign_select_uses"],
                         bipolar["operations"]["rac_lookups_issued"])
        self.assertEqual(datapath_widths(arch(cols=1)), (14, 16, 20))
        self.assertEqual(datapath_widths(arch(mu=8, cols=32)), (14, 17, 22))

    def test_boundary_flags_and_class_aggregation(self):
        commands = [SimpleNamespace(tokens=1, channels=1, k=5, first=True,
                                    last=False, count=4),
                    SimpleNamespace(tokens=1, channels=1, k=1, first=False,
                                    last=True, count=4)]
        total = aggregate_activity(arch(), workload(planes=1), commands)
        self.assertEqual(total["operations"]["dense_equivalent_macs"], 4 * (5 + 1))
        self.assertEqual(total["operations"]["rac_lookups_useful"], 4 * (2 + 1))
        self.assertEqual(total["operations"]["offset_scale_multiplies"], 8)
        self.assertEqual(total["local_storage"]["psum_clear_words"], 4 * 8)
        self.assertEqual(total["local_storage"]["psum_output_word_reads"], 4)
        # Each K descriptor is independently rounded up to bytes.
        self.assertEqual(total["dram_bytes"]["keys"], 4 * (1 + 1))


if __name__ == "__main__":
    unittest.main()
