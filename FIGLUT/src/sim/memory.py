"""Shared input DMA / scalar configuration and single- or double-buffer service.

The next descriptor may use the idle input bank while a command executes.
The DMA is in-order. A pending prefetch and current output flush use the same
port. The flush follows both the command and the prefetch; the next command
starts after the flush. No output is streamed to DRAM before its tile is ready.
"""
from dataclasses import dataclass
from itertools import islice

from schedule import CommandClass, ceil_div, dim_classes, phase_cycles, segment_pattern


@dataclass(frozen=True)
class Service:
    config_cycles: int
    read_bursts: int
    write_bursts: int
    dma_read: int
    dma_write: int
    load: int
    store: int


def descriptor_service(activity, mem):
    payload = activity["dram_bytes"]
    read_bursts = sum(ceil_div(payload[name], mem.burst_bytes)
                      for name in ("act", "keys", "alpha", "z"))
    write_bursts = ceil_div(payload["output"], mem.burst_bytes)
    per_burst = mem.burst_latency + ceil_div(mem.burst_bytes, mem.bytes_per_cycle)
    read = read_bursts * per_burst
    write = write_bursts * per_burst
    cfg = ceil_div(activity["cfg_writes"]["total"], mem.cfg_words_per_cycle)
    load = read if mem.feed == "dma" else cfg if mem.feed == "config" else 0
    store = write if mem.feed == "dma" else 0
    return Service(cfg, read_bursts, write_bursts, read, write, load, store)


def _overlap(cfg, classes, service):
    """Sum min(previous command, next load) with bounded work per class.

    For most interior boundaries the preceding command has neither CLEAR nor
    STREAM. Only the second descriptor sees CLEAR in its predecessor. The
    first descriptor of each output tile sees the preceding tile's STREAM.
    Handle these two transitions explicitly to preserve ordering on tails.
    """
    a, w = cfg.arch, cfg.workload
    if cfg.memory.banks == 1 or cfg.memory.feed == "resident":
        return 0
    first_two = list(islice(segment_pattern(a, w), 2))
    first_k, _, single = first_two[0]

    def cycles(t, n, first, last):
        c = CommandClass(t, n, first_k, first, last, 1)
        return sum(phase_cycles(a, w, c).values())

    hidden = 0
    for c in classes:
        if not c.first:
            normal = cycles(c.tokens, c.channels, False, False)
            hidden += c.count * min(normal, service(c).load)

    # Compose adjacent n-tiles, repeated n-runs, and repeated t-runs.
    # Only the crossing pair contributes when concatenating two sequences.
    previous_last = None
    for t, nt in dim_classes(w.tokens, a.token_tile):
        row_first_load = None
        row_last = None
        row_hidden = 0
        for n, nn in dim_classes(w.channels, a.rows * a.lanes):
            first_load = service(CommandClass(t, n, first_k, True, single, 1)).load
            if row_first_load is None:
                row_first_load = first_load
            if row_last is not None:
                row_hidden += min(row_last, first_load)
            row_last = cycles(t, n, single, True)
            row_hidden += (nn - 1) * min(row_last, first_load)
            if not single:
                k, first, last = first_two[1]
                second_load = service(CommandClass(t, n, k, first, last, 1)).load
                normal = cycles(t, n, False, False)
                cleared = cycles(t, n, True, False)
                row_hidden += nn * (min(cleared, second_load) - min(normal, second_load))
        if previous_last is not None:
            hidden += min(previous_last, row_first_load)
        hidden += nt * row_hidden + (nt - 1) * min(row_last, row_first_load)
        previous_last = row_last
    return hidden


def analyze_memory(cfg, classes, service, command_cycles):
    """Service totals are raw resources. Only services for the chosen feed
    contribute to system_cycles. Other feed costs are reported for comparison.
    """
    mem = cfg.memory
    totals = {name: 0 for name in Service.__dataclass_fields__}
    for c in classes:
        req = service(c)
        for key in totals:
            totals[key] += getattr(req, key) * c.count
    hidden = _overlap(cfg, classes, service)
    elapsed = command_cycles + totals["load"] + totals["store"] - hidden
    return {
        "cfg_cycles": totals["config_cycles"],
        "dma_read_bursts": totals["read_bursts"],
        "dma_write_bursts": totals["write_bursts"],
        "dma_read_bus_bytes": totals["read_bursts"] * mem.burst_bytes,
        "dma_write_bus_bytes": totals["write_bursts"] * mem.burst_bytes,
        "dma_read_cycles": totals["dma_read"],
        "dma_write_cycles": totals["dma_write"],
        "input_service_cycles": totals["load"],
        "output_service_cycles": totals["store"],
        "read_compute_overlap_cycles": hidden,
        "exposed_input_cycles": totals["load"] - hidden,
        "system_cycles": elapsed,
    }


def _ordered_commands(a, w):
    for t0 in range(0, w.tokens, a.token_tile):
        t = min(a.token_tile, w.tokens - t0)
        for n0 in range(0, w.channels, a.rows * a.lanes):
            n = min(a.rows * a.lanes, w.channels - n0)
            k0 = 0
            for k, first, last in segment_pattern(a, w):
                yield (t0, n0, k0), CommandClass(t, n, k, first, last, 1)
                k0 += k


def memory_timeline(cfg, service, limit=64):
    """Emit absolute [start, stop) intervals; one lookahead preserves last store timing."""
    a, w, mem = cfg.arch, cfg.workload, cfg.memory
    prefix = list(islice(_ordered_commands(a, w), limit + 1))
    records = []
    load_start = 0
    command_ready = 0
    for i, ((t0, n0, k0), c) in enumerate(prefix[:limit]):
        current = service(c)
        load_end = load_start + current.load
        start = max(load_end, command_ready)
        end = start + sum(phase_cycles(a, w, c).values())
        next_load = service(prefix[i + 1][1]).load if i + 1 < len(prefix) else 0
        store_start = max(end, start + next_load) if mem.banks == 2 else end
        store_end = store_start + current.store
        records.append({
            "descriptor": i, "bank": i % mem.banks,
            "token_start": t0, "channel_start": n0, "k_start": k0,
            "quantization_group": k0 // w.group_size,
            "tokens": c.tokens, "channels": c.channels, "k": c.k,
            "first": c.first, "last": c.last,
            "input": [load_start, load_end], "command": [start, end],
            "output_flush": [store_start, store_end] if current.store else None,
        })
        load_start = start if mem.banks == 2 else store_end
        command_ready = store_end
    return records
