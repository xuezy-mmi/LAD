"""FIGLUT analytical performance model. Public Python entry point: analyze(config)."""
from dataclasses import asdict

from activity import aggregate_activity, datapath_widths, descriptor_activity
from encoding import mapping_profile
from memory import analyze_memory, descriptor_service, memory_timeline
from schedule import analyze_schedule, ceil_div, command_classes, table_link_beats


def analyze(config, trace=False):
    """Return a JSON-serializable report for one dense T×K times N×K^T GEMM.

    Aggregation depends on descriptor shape classes, not the number of scalar
    operations. The optional global timeline is a bounded prefix of the actual
    descriptor traversal. Per-plane timelines cover every distinct class.
    """
    a, w, m = config.arch, config.workload, config.memory
    classes = command_classes(a, w)
    schedule = analyze_schedule(a, w, trace)
    activity = aggregate_activity(a, w, classes)
    services = {}
    largest_input = 0
    trace_counts = {}
    for c in classes:
        counts = descriptor_activity(a, w, c.tokens, c.channels, c.k, c.first, c.last)
        key = (c.tokens, c.channels, c.k, c.first, c.last)
        services[key] = descriptor_service(counts, m)
        if trace:
            trace_counts[key] = counts
        largest_input = max(largest_input, counts["dram_bytes"]["read"])

    def service(c):
        return services[c.tokens, c.channels, c.k, c.first, c.last]

    channels = a.rows * a.lanes
    pes = a.slices * a.cols * a.rows
    racs = pes * a.lanes
    profile = mapping_profile(w.mode, a.mu)
    aligned, table, psum = datapath_widths(a)
    psum_bytes = ceil_div(min(w.tokens, a.token_tile), a.slices) * a.slices * channels * 4
    for name, needed in (("input_bank_bytes", largest_input), ("psum_bytes", psum_bytes)):
        limit = getattr(m, name)
        if limit and needed > limit:
            raise ValueError(f"memory.{name}={limit} B is too small for this tiling "
                             f"(requires {needed} B); change tile geometry or capacity")
    resources = {
        "pes": pes, "racs": racs, "generators": a.slices * a.cols,
        "physical_k": a.cols * a.mu, "physical_channels": channels,
        "aligned_element_bits": aligned, "table_entry_bits": table, "array_psum_bits": psum,
        "lut_entries_per_pe": profile.entries, "lut_table_bits_per_pe": profile.entries * table,
        "generator_adds_per_build": profile.generator_adds,
        "generator_tree_adder_levels": profile.depth,
        "table_link_beats": table_link_beats(a, w),
        "effective_issue_interval": max(a.issue_interval, table_link_beats(a, w)),
        "pe_table_storage_bits": pes * profile.entries * table,
        "input_payload_peak_per_bank_bytes": largest_input,
        "input_banks_reserved_bytes": (m.input_bank_bytes or largest_input) * m.banks,
        "active_psum_scratch_bytes": psum_bytes,
        "output_staging_peak_bytes": 4 * min(w.tokens, a.token_tile) * min(w.channels, channels)
                                     if m.feed == "dma" else 0,
    }
    cycles = schedule["command_cycles"]
    timing = analyze_memory(config, classes, service, cycles)
    total = timing["system_cycles"]
    ops = activity["operations"]
    eq = 2 * ops["dense_equivalent_macs"]
    timing.update({
        "command_cycles": cycles, "core_cycles_without_stream": cycles - schedule["phases"]["stream"],
        "command_latency_us": cycles / a.clock_mhz, "latency_us": total / a.clock_mhz,
        "dense_equivalent_ops": eq, "effective_tops": eq * a.clock_mhz / (total * 1e6),
        "command_effective_tops": eq * a.clock_mhz / (cycles * 1e6),
    })
    useful = ops["rac_lookups_useful"]
    utilization = {
        "issue_slot_fraction": useful / ops["rac_slots"],
        "useful_given_issued_fraction": useful / ops["rac_lookups_issued"],
        "command_rac_fraction": useful / (racs * cycles),
        "system_rac_fraction": useful / (racs * total),
        "k_packing_fraction": ops["dense_equivalent_macs"] * w.planes / (useful * a.mu),
    }
    if trace:
        for entry in schedule["trace"]:
            info = entry["command_class"]
            key = (info["tokens"], info["channels"], info["k"], info["first"], info["last"])
            entry["activity_per_command"] = trace_counts[key]
        timeline = memory_timeline(config, service)
        schedule["trace"] = {
            "command_classes": schedule["trace"], "memory_timeline": timeline,
            "descriptors_shown": len(timeline), "descriptors_total": schedule["commands"],
        }
    return {
        "schema_version": 1, "config": asdict(config), "resources": resources,
        "schedule": schedule, "activity": activity, "timing": timing,
        "utilization": utilization,
    }
