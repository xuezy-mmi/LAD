#!/usr/bin/env python3
"""Run, sweep or numerically check the configurable FIGLUT analytical model."""
import argparse
import csv
import json
import sys
from contextlib import contextmanager, nullcontext
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import load_config, override
from core import analyze
from encoding import verify_demo


def option_value(text):
    """Keep bare mode names as strings; parse numbers and booleans with JSON types."""
    text = text.strip()
    if not text:
        raise ValueError("empty configuration value")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def assignment(text):
    key, separator, value = text.partition("=")
    parts = key.strip().split(".")
    if not separator or len(parts) != 2 or not all(parts):
        raise ValueError(f"expected section.field=value, got {text!r}")
    return ".".join(parts), value


def effective_config(args):
    cfg = load_config(args.config)
    for entry in args.settings:
        key, raw = assignment(entry)
        cfg = override(cfg, key, option_value(raw))
    return cfg


@contextmanager
def output_file(path):
    """Publish a complete report only after the entire run succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.",
                                newline="", encoding="utf-8", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with output_file(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def print_run(config, report):
    timing = report["timing"]
    phases = report["schedule"]["phases"]
    counts = report["activity"]
    ops, dram = counts["operations"], counts["dram_bytes"]
    util = report["utilization"]
    a, w = config.arch, config.workload
    print(f"FIGLUT-{a.variant}  {w.mode}  T={w.tokens}  N={w.channels}  "
          f"K={w.k}  planes={w.planes}  group_size={w.group_size}")
    print(f"阵列 {a.rows} 行 × {a.cols} 列 × {a.slices} 切片，"
          f"每 PE {a.lanes} RAC，μ={a.mu}")
    resources = report["resources"]
    print(f"每表链路传输 {resources['table_link_beats']} 拍，"
          f"有效 token 组发射间隔 {resources['effective_issue_interval']} 拍")
    print(f"时序（周期），系统供数路径 {config.memory.feed}，片上配置口和 DMA 服务分别估算")
    for name in ("command_cycles", "core_cycles_without_stream", "system_cycles",
                 "cfg_cycles", "dma_read_cycles", "dma_write_cycles", "read_compute_overlap_cycles"):
        print(f"  {name} = {timing[name]:,}")
    print("命令阶段（周期）  " + "  ".join(f"{name}={v:,}" for name, v in phases.items()))
    print(f"系统延时 {timing['latency_us']:.6g} µs，有效吞吐 {timing['effective_tops']:.6g} TOPS")
    print(f"RAC 查表 {ops['rac_lookups_useful']:,} 次有效 / {ops['rac_lookups_issued']:,} 次发出，"
          f"建表 {ops['lut_builds']:,} 次，建表加法 {ops['lut_generator_adds']:,} 次")
    print(f"位面缩放 {ops['plane_scale_multiplies']:,} 次，"
          f"偏移缩放 {ops['offset_scale_multiplies']:,} 次，"
          f"配置写 {counts['cfg_writes']['total']:,} 次")
    print(f"DRAM 有效载荷读取 {dram['read']:,} B，写入 {dram['write']:,} B")
    print(f"issue_slot_fraction={util['issue_slot_fraction']:.3%}  "
          f"command_rac_fraction={util['command_rac_fraction']:.3%}")


def run(args):
    if args.trace and args.json and args.trace.resolve() == args.json.resolve():
        raise ValueError("choose different paths for --trace and --json")
    config = effective_config(args)
    report = analyze(config, trace=args.trace is not None)
    print_run(config, report)
    if args.json:
        write_json(args.json, report)
        print(f"JSON {args.json}")
    if args.trace:
        write_json(args.trace, report["schedule"]["trace"])
        print(f"轨迹 {args.trace}")


def sweep_metrics(report):
    """Tabular DSE output; units in field names, non-additive cycles kept distinct."""
    timing = report["timing"]
    row = {name: timing[name] for name in (
        "command_cycles", "core_cycles_without_stream", "system_cycles", "cfg_cycles",
        "dma_read_cycles", "dma_write_cycles", "read_compute_overlap_cycles",
        "latency_us", "effective_tops")}
    row["table_link_beats"] = report["resources"]["table_link_beats"]
    row["effective_issue_interval"] = report["resources"]["effective_issue_interval"]
    counts = report["activity"]
    row.update({name: counts["operations"][name] for name in (
        "rac_lookups_useful", "rac_lookups_issued", "lut_generator_adds")})
    row["cfg_writes"] = counts["cfg_writes"]["total"]
    row["dram_read_bytes"] = counts["dram_bytes"]["read"]
    row["dram_write_bytes"] = counts["dram_bytes"]["write"]
    row["table_link_bits_between_rows"] = counts["interconnect_bits"]["tables_between_rows"]
    row.update({name: report["utilization"][name] for name in (
        "issue_slot_fraction", "command_rac_fraction")})
    return row


def sweep(args):
    base = effective_config(args)
    axes = {}
    for entry in args.axis:
        key, values = assignment(entry)
        if key in axes:
            raise ValueError(f"duplicate sweep axis {key!r}")
        axes[key] = [option_value(v) for v in values.split(",")]

    target = output_file(args.csv) if args.csv else nullcontext(sys.stdout)
    with target as stream:
        writer = None
        points = 0
        for values in product(*axes.values()):
            config = base
            row = dict(zip(axes, values))
            for key, value in row.items():
                config = override(config, key, value)
            row.update(sweep_metrics(analyze(config)))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            points += 1
    if args.csv:
        print(f"{points} 个设计点已写入 {args.csv}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="base JSON configuration")
    common.add_argument("--set", dest="settings", action="append", default=[],
                        metavar="SECTION.FIELD=VALUE", help="override one parameter (repeatable)")

    normal = subs.add_parser("run", parents=[common], help="analyze one design")
    normal.add_argument("--json", type=Path, help="write the complete machine-readable report")
    normal.add_argument("--trace", type=Path, help="write representative command timelines")
    scanning = subs.add_parser("sweep", parents=[common], help="run a Cartesian parameter sweep")
    scanning.add_argument("--axis", action="append", required=True, metavar="SECTION.FIELD=V1,V2",
                          help="one comma-separated sweep axis (repeatable)")
    scanning.add_argument("--csv", type=Path, help="write the sweep table to this file (default stdout)")
    subs.add_parser("verify", help="check the three mappings against a dense numerical example")

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "run")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run(args)
        elif args.command == "sweep":
            sweep(args)
        else:
            result = verify_demo()
            print("三种映射与稠密点积校验通过，原生 BCQ 码本回编码校验通过")
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"figlut: {exc}\n")


if __name__ == "__main__":
    main()
