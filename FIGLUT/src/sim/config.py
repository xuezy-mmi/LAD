"""Validated, immutable configuration for the FIGLUT DSE model.

The analytical domain is positive GEMM shapes, 1..8 weight planes and LUT
width mu=1..16. All timing parameters are cycles; clock_mhz converts those
cycles to wall time. Geometry other than the default is an analytical design
point and must be separately implemented to validate physical timing.
"""

from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path


def _int_range(name, value, minimum=1, maximum=None):
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        limits = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be an integer {limits}, got {value!r}")


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")


@dataclass(frozen=True)
class Architecture:
    mu: int = 4
    rows: int = 2
    cols: int = 16
    lanes: int = 32
    slices: int = 4
    token_tile: int = 32
    key_pes_per_cycle: int = 1
    issue_interval: int = 1
    generator_latency: int = 1
    row_hop_latency: int = 1
    rac_latency: int = 1
    output_words_per_cycle: int = 1
    table_link_bits_per_cycle: int = 0  # zero transfers an entire table in one cycle
    clock_mhz: float = 100.0
    variant: str = "I"

    def __post_init__(self):
        _int_range("arch.mu", self.mu, 1, 16)
        _int_range("arch.table_link_bits_per_cycle", self.table_link_bits_per_cycle, minimum=0)
        for name in ("rows", "cols", "lanes", "slices", "token_tile", "key_pes_per_cycle",
                     "issue_interval", "generator_latency", "row_hop_latency", "rac_latency",
                     "output_words_per_cycle"):
            _int_range(f"arch.{name}", getattr(self, name))
        if type(self.clock_mhz) not in (int, float) or not math.isfinite(self.clock_mhz) or self.clock_mhz <= 0:
            raise ValueError("arch.clock_mhz must be a finite positive number")
        _choice("arch.variant", self.variant, ("I", "F"))


@dataclass(frozen=True)
class Workload:
    tokens: int = 32
    channels: int = 64
    k: int = 64
    planes: int = 4
    group_size: int = 128
    mode: str = "bcq"

    def __post_init__(self):
        for name in ("tokens", "channels", "k", "group_size"):
            _int_range(f"workload.{name}", getattr(self, name))
        _int_range("workload.planes", self.planes, 1, 8)
        _choice("workload.mode", self.mode, ("binary", "bipolar", "bcq"))


@dataclass(frozen=True)
class Memory:
    feed: str = "dma"
    banks: int = 2
    bytes_per_cycle: int = 16
    burst_bytes: int = 64
    burst_latency: int = 0
    cfg_words_per_cycle: int = 1
    input_bank_bytes: int = 0  # zero sizes a bank to the live input payload
    psum_bytes: int = 0  # zero sizes the scratchpad to the active allocation

    def __post_init__(self):
        _choice("memory.feed", self.feed, ("dma", "config", "resident"))
        _int_range("memory.banks", self.banks, 1, 2)
        for name in ("bytes_per_cycle", "burst_bytes", "cfg_words_per_cycle"):
            _int_range(f"memory.{name}", getattr(self, name))
        for name in ("burst_latency", "input_bank_bytes", "psum_bytes"):
            _int_range(f"memory.{name}", getattr(self, name), minimum=0)


_SECTIONS = {"arch": Architecture, "workload": Workload, "memory": Memory}


@dataclass(frozen=True)
class Configuration:
    arch: Architecture = field(default_factory=Architecture)
    workload: Workload = field(default_factory=Workload)
    memory: Memory = field(default_factory=Memory)

    def __post_init__(self):
        for section, schema in _SECTIONS.items():
            if not isinstance(getattr(self, section), schema):
                raise ValueError(f"{section} must be a {schema.__name__} instance")


def _check_keys(values, allowed, context):
    if not isinstance(values, dict):
        raise ValueError(f"{context} must be a JSON object")
    for name in values:
        if name not in allowed:
            raise ValueError(f"unknown {context} field {name!r}; valid fields: {', '.join(allowed)}")


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON field {key!r}")
        value[key] = item
    return value


def load_config(path=None):
    """Read an optional partial configuration; omitted sections and fields use defaults."""
    if path is None:
        return Configuration()
    with Path(path).open(encoding="utf-8") as source:
        values = json.load(source, object_pairs_hook=_unique_object)
    _check_keys(values, _SECTIONS, "configuration")
    sections = {}
    for name, partial in values.items():
        schema = _SECTIONS[name]
        _check_keys(partial, [f.name for f in fields(schema)], name)
        sections[name] = schema(**partial)
    return Configuration(**sections)


def override(config, dotted_name, value):
    """Construct one DSE point by replacing a single section.field with a typed value."""
    parts = dotted_name.split(".") if isinstance(dotted_name, str) else []
    if len(parts) != 2 or parts[0] not in _SECTIONS:
        raise ValueError(f"expected arch.field, workload.field or memory.field, got {dotted_name!r}")
    section, name = parts
    current = getattr(config, section)
    _check_keys({name: value}, [f.name for f in fields(current)], section)
    return replace(config, **{section: replace(current, **{name: value})})

