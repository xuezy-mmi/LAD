"""FIGLUT per-descriptor counts, in integer operations, transfers, bits or bytes.

The host repacks keys per descriptor. DRAM counts packed payload, separate
from DMA service. Wide combinational RTL reads count logical consumption;
these are not SRAM macro transactions or switching-energy estimates.
"""
from encoding import mapping_profile


def _ceil_div(value, width):
    return (value + width - 1) // width


def datapath_widths(arch):
    """Aligned input, LUT entry, row partial sum widths (in bits).

    The reference I ports are fixed even when instantiating fewer columns.
    Hypothetical wider geometries grow to hold mu terms and cols table sums.
    """
    if arch.variant == "F":
        return 32, 32, 32
    table = max(16, 14 + (arch.mu - 1).bit_length())
    return 14, table, max(20, table + (arch.cols - 1).bit_length())


def descriptor_activity(arch, work, t, n, k, first, last):
    """Count a single local token tile, channel tile and K segment.

    Useful RAC queries require a valid channel and at least one valid K
    element. Issued counts the register-enabled lanes including physical
    channel and column tails. Slots also includes the masked tail slices.
    """
    rows, cols, lanes = arch.rows, arch.cols, arch.lanes
    mu, slices = arch.mu, arch.slices
    profile = mapping_profile(work.mode, mu)
    aligned_bits, table_bits, sum_bits = datapath_widths(arch)
    capacity_n = rows * lanes
    active = t > 0 and n > 0 and k > 0
    q = work.planes if active else 0
    token_planes = t * q
    groups = _ceil_div(t, slices)
    valid_cols = _ceil_div(k, mu) if active else 0

    cfg = {"act": t * k if active else 0, "keys": n * q * valid_cols,
           "alpha": n * q, "z": n if active else 0}
    cfg["total"] = sum(cfg.values())
    outputs = t * n if last else 0
    dram = {"act": 2 * cfg["act"], "keys": _ceil_div(mu * cfg["keys"], 8),
            "alpha": 4 * cfg["alpha"], "z": 4 * cfg["z"], "output": 4 * outputs}
    dram["read"] = dram["act"] + dram["keys"] + dram["alpha"] + dram["z"]
    dram["write"] = dram["output"]

    builds = token_planes * cols
    pe_tables = builds * rows
    lookups = pe_tables * lanes
    key_vectors = q * rows * cols
    sourced_vectors = q * rows * valid_cols
    plane_updates = t * n * q
    offset_updates = t * n if active else 0
    updates = plane_updates + offset_updates
    xsum_writes = t if active else 0
    clear_writes = groups * slices * capacity_n if first and t and n else 0
    integer = arch.variant == "I"
    useful_inputs = token_planes * k

    operations = {
        "dense_equivalent_macs": t * n * k,
        "prealign_exponent_reductions": token_planes if integer else 0,
        "prealign_values": useful_inputs if integer else 0,
        "fp16_to_fp32_values": 0 if integer else useful_inputs,
        "lut_builds": builds,
        "lut_builds_with_valid_k": token_planes * valid_cols,
        "lut_entries_generated": builds * profile.entries,
        "lut_generator_adds": builds * profile.generator_adds,
        "rac_lookups_useful": token_planes * n * valid_cols,
        "rac_lookups_issued": lookups,
        "rac_slots": groups * slices * q * cols * capacity_n,
        "half_table_sign_select_uses": lookups if profile.uses_symmetry else 0,
        "rac_accum_add_sub": lookups,
        "xsum_column_adds": pe_tables,
        "plane_scale_multiplies": plane_updates,
        "offset_scale_multiplies": offset_updates,
        "psum_fp32_adds": updates,
        "integer_sum_to_fp32_uses": updates if integer else 0,
    }
    tile_buffer = {
        # Each valid token replays an entire row for each plane.
        "act_row_reads": token_planes,
        "act_read_bits": token_planes * cols * mu * 16,
        "act_valid_elements_read": useful_inputs,
        # Padded columns receive literals from the input mux, still load PE keys.
        "key_vector_load_slots": key_vectors,
        "key_vector_reads": sourced_vectors,
        "key_read_bits": sourced_vectors * lanes * mu,
        "zero_key_vectors_injected": key_vectors - sourced_vectors,
        # Wide coefficient vectors may be held/broadcast to all token groups.
        "alpha_vector_fetches": q,
        "alpha_fetch_bits": q * capacity_n * 32,
        "z_vector_fetches": int(active),
        "z_fetch_bits": int(active) * capacity_n * 32,
    }

    table_payload = table_bits * profile.entries
    col_hops = token_planes * rows * (cols - 1)
    interconnect = {
        "key_broadcast_source": key_vectors * lanes * mu,
        "key_broadcast_delivered": key_vectors * slices * lanes * mu,
        "activation_skew_register_hops": token_planes * mu * aligned_bits * (cols * (cols - 1) // 2),
        "generator_to_first_row": builds * table_payload,
        "tables_between_rows": builds * (rows - 1) * table_payload,
        "lane_psums_between_cols": col_hops * lanes * sum_bits,
        "xsum_between_cols": col_hops * sum_bits,
        "lane_psums_last_col_to_retire": token_planes * capacity_n * sum_bits,
    }
    local = {
        "pe_key_register_writes": key_vectors * slices * lanes,
        "pe_key_operand_uses": lookups,
        "pe_table_captures": pe_tables,
        "pe_table_write_bits": pe_tables * table_payload,
        "pe_table_word_reads": lookups,
        "pe_table_xsum_operand_uses": pe_tables,
        "pe_lane_sum_register_writes": lookups,
        "xsum_register_writes": pe_tables,
        # Only row 0, plane 0 captures the xsum for the offset pass.
        "offset_sum_word_writes": xsum_writes,
        "offset_sum_word_broadcasts": xsum_writes,
        "exponent_word_writes": token_planes if integer else 0,
        "psum_clear_words": clear_writes,
        "psum_update_word_reads": updates,
        "psum_update_word_writes": updates,
        "psum_output_word_reads": outputs,
    }
    return {"operations": operations, "cfg_writes": cfg, "dram_bytes": dram,
            "tile_buffer": tile_buffer, "interconnect_bits": interconnect,
            "local_storage": local}


def aggregate_activity(arch, work, classes):
    """Sum nested counters weighted by the number of commands per shape."""
    result = {}
    for cmd in classes:
        one = descriptor_activity(arch, work, cmd.tokens, cmd.channels,
                                  cmd.k, cmd.first, cmd.last)
        for section, counters in one.items():
            totals = result.setdefault(section, {})
            for name, value in counters.items():
                totals[name] = totals.get(name, 0) + value * cmd.count
    return result
