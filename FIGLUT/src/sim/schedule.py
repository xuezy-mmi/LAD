"""Closed-form FIGLUT command timing. All intervals are in accelerator cycles.

The axis order is token tile, output-channel tile, K descriptor, bit plane,
token group. Command timing reproduces the completed-command observation in
tb_figlut_top. Host configuration and DMA do not advance these local clocks.
"""
from collections import Counter
from dataclasses import asdict, dataclass
from math import gcd

from activity import datapath_widths
from encoding import mapping_profile


def ceil_div(n, d):
    return (n + d - 1) // d


def dim_classes(size, capacity):
    """(width, repeat count) in traversal order for an outer tiling axis."""
    full, tail = divmod(size, capacity)
    return ([(capacity, full)] if full else []) + ([(tail, 1)] if tail else [])


def segment_pattern(arch, work):
    """Yield (length, first, last) for one tile. K boundaries are global.

    A new descriptor packs its first K element into local column zero, even
    if it starts between physical tile boundaries.
    """
    if work.k == 0:
        yield 0, True, True
        return
    width = arch.cols * arch.mu
    start = 0
    while start < work.k:
        stop = min(work.k, (start // width + 1) * width,
                   (start // work.group_size + 1) * work.group_size)
        yield stop - start, start == 0, stop == work.k
        start = stop


def _segment_counts(size, physical, group):
    """Count gaps in the union of two grids without expanding a long K axis.

    Start with the denser grid. Each internal boundary of the sparser grid
    can split at most one dense interval. Split positions repeat modulo the
    dense spacing, so entire periods can be counted in one pass.
    """
    if size == 0:
        return {(0, True, True): 1}
    dense, sparse = sorted((physical, group))
    full, tail = divmod(size, dense)
    full_end = full * dense
    lengths = Counter({dense: full})
    internal = max(0, (full_end - 1) // sparse)
    period = dense // gcd(dense, sparse)
    periods, extra = divmod(internal, period)
    for step in range(1, period if periods else extra + 1):
        split = step * sparse % dense
        repeats = periods + int(step <= extra)
        lengths[dense] -= repeats
        lengths[split] += repeats
        lengths[dense - split] += repeats
    if tail:
        next_sparse = (full_end // sparse + 1) * sparse
        if next_sparse < size:
            lengths[next_sparse - full_end] += 1
            lengths[size - next_sparse] += 1
        else:
            lengths[tail] += 1

    first = min(size, dense)
    if first == size:
        return {(size, True, True): 1}
    # Distance to the latest *strictly* preceding boundary (including 0).
    last = min((size - 1) % physical + 1, (size - 1) % group + 1)
    lengths[first] -= 1
    lengths[last] -= 1
    result = {(first, True, False): 1}
    result.update({(length, False, False): count for length, count in lengths.items() if count})
    result[last, False, True] = 1
    return result


@dataclass(frozen=True)
class CommandClass:
    tokens: int
    channels: int
    k: int
    first: bool
    last: bool
    count: int


def command_classes(arch, work):
    """Compact, mutually exclusive classes of actual descriptors; no tile replay."""
    segments = _segment_counts(work.k, arch.cols * arch.mu, work.group_size)
    return [
        CommandClass(t, n, k, first, last, t_count * n_count * k_count)
        for t, t_count in dim_classes(work.tokens, arch.token_tile)
        for n, n_count in dim_classes(work.channels, arch.rows * arch.lanes)
        for (k, first, last), k_count in segments.items()
    ]


def table_link_beats(arch, work):
    """Transfers per table on one generator/PE north port; zero width means parallel."""
    width = getattr(arch, "table_link_bits_per_cycle", 0)
    if width == 0:
        return 1
    _, entry_bits, _ = datapath_widths(arch)
    return ceil_div(mapping_profile(work.mode, arch.mu).entries * entry_bits, width)


def phase_cycles(arch, work, cls):
    """Nonoverlapping phase occupancies for one descriptor (all planes combined).

    The clock starts immediately after the command acceptance edge. A full
    PE row/column of keys and every physical row of the drain barrier remain
    present on tails. The last issued group is followed by the retiming delay
    of the generator, row hops and horizontal RAC chain. Each result interface
    beat packs consecutive scalar words in token-major order.
    """
    groups = ceil_div(cls.tokens, arch.slices)
    planes = work.planes if cls.k else 0
    load = ceil_div(arch.rows * arch.cols, arch.key_pes_per_cycle)
    # The generator-to-first-row and each row-to-row link operate independently.
    # A PE starts forwarding only after capturing the entire table.
    beats = table_link_beats(arch, work)
    issuing = 1 + (groups - 1) * max(arch.issue_interval, beats)
    drain = (arch.generator_latency + arch.rows * (arch.row_hop_latency + beats - 1)
             + arch.cols * arch.rac_latency)
    return {
        "clear": groups if cls.first else 0,
        "load_keys": planes * load,
        "issue": planes * issuing,
        "drain": planes * drain,
        "offset": groups if planes else 0,
        "stream": ceil_div(cls.tokens * cls.channels, arch.output_words_per_cycle) if cls.last else 0,
        "finish": 1,
        "observe_done": 1,
    }


def _trace(arch, work, cls, phases):
    """One representative instance; boundary offsets are relative to acceptance."""
    events = []
    cycle = 0

    def append(name, duration, **detail):
        nonlocal cycle
        if duration:
            events.append(dict(phase=name, start=cycle, stop=cycle + duration, **detail))
            cycle += duration

    beats = table_link_beats(arch, work)
    interval = max(arch.issue_interval, beats)
    append("clear", phases["clear"])
    for plane in range(work.planes if cls.k else 0):
        for name in ("load_keys", "issue", "drain"):
            detail = {"plane": plane}
            if name == "issue":
                groups = ceil_div(cls.tokens, arch.slices)
                detail.update(groups=groups, group_interval=interval, table_link_beats=beats,
                              last_group_tokens=cls.tokens - (groups - 1) * arch.slices,
                              last_issue_cycle=cycle + (groups - 1) * interval)
            if name == "drain":
                # Zero-based cycle occupied by the final retirement handshake.
                detail["last_retire_cycle"] = cycle + phases[name] // work.planes - 1
            append(name, phases[name] // work.planes, **detail)
    for name in ("offset", "stream", "finish", "observe_done"):
        append(name, phases[name])
    return {"command_class": asdict(cls), "cycles_per_command": cycle, "events": events}


def analyze_schedule(arch, work, trace=False):
    """Aggregate command phases by class. Trace entries describe representatives."""
    classes = command_classes(arch, work)
    total = Counter()
    traces = []
    for cls in classes:
        phases = phase_cycles(arch, work, cls)
        for name, duration in phases.items():
            total[name] += duration * cls.count
        if trace:
            traces.append(_trace(arch, work, cls, phases))
    result = {
        "command_cycles": sum(total.values()),
        "phases": dict(total),
        "commands": sum(cls.count for cls in classes),
        "tiles": sum(cls.count for cls in classes if cls.last),
    }
    if trace:
        result["trace"] = traces
    return result
