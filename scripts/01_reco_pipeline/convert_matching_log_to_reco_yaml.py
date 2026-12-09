#!/usr/bin/env python3
"""Convert an online matching text file into reconstruction-ready event YAML.

Each non-empty input line must have this form::

    GPS_SECONDS.FRACTION: [(DU_ID, DU_NANOSECONDS), ...]

The reconstruction contract calls the hardware ``du_nanoseconds`` map
``time``.  The converter records that mapping explicitly in
``du_nanoseconds_key`` without duplicating the large DU map in memory.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import tempfile
from typing import Iterable

import yaml


NANOSECONDS_PER_SECOND = 1_000_000_000
DEFAULT_GPS_UTC_OFFSET_SECONDS = 18
DEFAULT_TRIGGER_PATTERN = 1536
LINE_PATTERN = re.compile(
    r"^(?P<event_time>[0-9]+(?:\.[0-9]+)?)\s*:\s*(?P<pairs>\[.*\])\s*$"
)
KEY_SUFFIX_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


class MatchingLogError(ValueError):
    """Raised when a matching-log record cannot be represented safely."""


@dataclass(frozen=True)
class MatchingEvent:
    line_number: int
    gps_second: int
    reference_nanosecond: int
    du_nanoseconds: tuple[tuple[int, int], ...]

    @property
    def gps_time_text(self) -> str:
        return f"{self.gps_second}.{self.reference_nanosecond:09d}"

    def event_key(self, suffix: str) -> str:
        return f"{self.gps_time_text}_{self.line_number - 1}_{suffix}"


def parse_event_time(value: str, line_number: int) -> tuple[int, int]:
    try:
        timestamp = Decimal(value)
    except InvalidOperation as exc:
        raise MatchingLogError(
            f"line {line_number}: invalid GPS event time {value!r}"
        ) from exc
    if not timestamp.is_finite() or timestamp < 0:
        raise MatchingLogError(
            f"line {line_number}: GPS event time must be finite and non-negative"
        )
    scaled = timestamp * NANOSECONDS_PER_SECOND
    if scaled != scaled.to_integral_value():
        raise MatchingLogError(
            f"line {line_number}: GPS event time has precision finer than 1 ns"
        )
    total_nanoseconds = int(scaled)
    return divmod(total_nanoseconds, NANOSECONDS_PER_SECOND)


def parse_matching_line(line: str, line_number: int) -> MatchingEvent:
    match = LINE_PATTERN.fullmatch(line.strip())
    if match is None:
        raise MatchingLogError(
            f"line {line_number}: expected "
            "'GPS_SECONDS.FRACTION: [(DU_ID, DU_NANOSECONDS), ...]'"
        )
    gps_second, reference_nanosecond = parse_event_time(
        match.group("event_time"),
        line_number,
    )
    try:
        raw_pairs = ast.literal_eval(match.group("pairs"))
    except (SyntaxError, ValueError) as exc:
        raise MatchingLogError(
            f"line {line_number}: invalid DU/time pair list"
        ) from exc
    if not isinstance(raw_pairs, (list, tuple)) or not raw_pairs:
        raise MatchingLogError(
            f"line {line_number}: DU/time pair list must be non-empty"
        )

    parsed_pairs = []
    seen_dus = set()
    for pair_index, raw_pair in enumerate(raw_pairs, start=1):
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise MatchingLogError(
                f"line {line_number}, pair {pair_index}: expected (DU_ID, ns)"
            )
        du_id, du_nanosecond = raw_pair
        if (
            isinstance(du_id, bool)
            or isinstance(du_nanosecond, bool)
            or not isinstance(du_id, int)
            or not isinstance(du_nanosecond, int)
        ):
            raise MatchingLogError(
                f"line {line_number}, pair {pair_index}: DU_ID and ns must be integers"
            )
        if du_id <= 0:
            raise MatchingLogError(
                f"line {line_number}, pair {pair_index}: DU_ID must be positive"
            )
        if not 0 <= du_nanosecond < NANOSECONDS_PER_SECOND:
            raise MatchingLogError(
                f"line {line_number}, DU {du_id}: nanoseconds must be in "
                "[0, 1000000000)"
            )
        if du_id in seen_dus:
            raise MatchingLogError(
                f"line {line_number}: duplicate DU_ID {du_id}"
            )
        seen_dus.add(du_id)
        parsed_pairs.append((du_id, du_nanosecond))

    parsed_pairs.sort()
    return MatchingEvent(
        line_number=line_number,
        gps_second=gps_second,
        reference_nanosecond=reference_nanosecond,
        du_nanoseconds=tuple(parsed_pairs),
    )


def read_matching_log(
    input_path: Path,
    *,
    min_antennas: int,
    skip_invalid_lines: bool,
) -> tuple[list[MatchingEvent], list[str], int, str]:
    events = []
    warnings = []
    nonempty_lines = 0
    digest = hashlib.sha256()
    with input_path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                error = MatchingLogError(
                    f"line {line_number}: input is not valid UTF-8"
                )
                if not skip_invalid_lines:
                    raise error from exc
                warnings.append(str(error))
                continue
            if not line.strip():
                continue
            nonempty_lines += 1
            try:
                event = parse_matching_line(line, line_number)
            except MatchingLogError as exc:
                if not skip_invalid_lines:
                    raise
                warnings.append(str(exc))
                continue
            if len(event.du_nanoseconds) < min_antennas:
                warnings.append(
                    f"line {line_number}: skipped {len(event.du_nanoseconds)}-DU "
                    f"event below --min-antennas={min_antennas}"
                )
                continue
            events.append(event)
    if not events:
        raise MatchingLogError("no usable events remained after parsing and filtering")
    return events, warnings, nonempty_lines, digest.hexdigest()


def utc_text(
    gps_second: int,
    reference_nanosecond: int,
    gps_utc_offset_seconds: int,
) -> str:
    utc_second = datetime.fromtimestamp(
        gps_second,
        tz=timezone.utc,
    ) - timedelta(seconds=gps_utc_offset_seconds)
    return (
        utc_second.strftime("%Y-%m-%dT%H:%M:%S")
        + f".{reference_nanosecond:09d}Z"
    )


def event_payload(
    event: MatchingEvent,
    *,
    source_name: str,
    trigger_pattern: int,
    gps_utc_offset_seconds: int,
) -> dict:
    times = dict(event.du_nanoseconds)
    values = list(times.values())
    return {
        "utc_time": utc_text(
            event.gps_second,
            event.reference_nanosecond,
            gps_utc_offset_seconds,
        ),
        "gps_time": event.gps_time_text,
        "source_type": "aircraft_candidate",
        "source_file": source_name,
        "source_line": event.line_number,
        "index": event.line_number - 1,
        "arrival_time_mode": "hardware",
        "du_nanoseconds_key": "time",
        "trigger_pattern_source": "inferred_default",
        "trigger_pattern_default": trigger_pattern,
        "event_reference_minus_min_du_ns": (
            event.reference_nanosecond - min(values)
        ),
        "du_id": list(times),
        "trigger_pattern": {
            du_id: trigger_pattern
            for du_id in times
        },
        "time": dict(times),
    }


def build_payload(
    events: Iterable[MatchingEvent],
    *,
    source_name: str,
    key_suffix: str,
    trigger_pattern: int,
    gps_utc_offset_seconds: int,
) -> dict:
    payload = {}
    for event in events:
        key = event.event_key(key_suffix)
        if key in payload:
            raise MatchingLogError(f"duplicate output event key {key!r}")
        payload[key] = event_payload(
            event,
            source_name=source_name,
            trigger_pattern=trigger_pattern,
            gps_utc_offset_seconds=gps_utc_offset_seconds,
        )
    return payload


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
        text=True,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


@contextmanager
def destination_locks(paths: Iterable[Path]):
    """Serialize the overwrite check and publication for every destination."""
    parents = sorted({path.parent for path in paths}, key=str)
    with ExitStack() as stack:
        for parent in parents:
            parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(
                (parent / ".matching-log-conversion.lock").open("a+")
            )
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


class _HashingBinaryWriter:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()
        self.bytes_written = 0

    def write(self, text: str) -> int:
        data = text.encode("utf-8")
        written = self.handle.write(data)
        if written != len(data):
            raise OSError(f"short write: expected {len(data)} bytes, wrote {written}")
        self.digest.update(data)
        self.bytes_written += written
        return len(text)


def atomic_write_yaml_events(
    path: Path,
    events: Iterable[MatchingEvent],
    *,
    source_name: str,
    key_suffix: str,
    trigger_pattern: int,
    gps_utc_offset_seconds: int,
) -> tuple[str, int]:
    """Stream one top-level event at a time to cap peak serialization memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as binary_handle:
            writer = _HashingBinaryWriter(binary_handle)
            for event in events:
                yaml.dump(
                    {
                        event.event_key(key_suffix): event_payload(
                            event,
                            source_name=source_name,
                            trigger_pattern=trigger_pattern,
                            gps_utc_offset_seconds=gps_utc_offset_seconds,
                        )
                    },
                    stream=writer,
                    Dumper=yaml.SafeDumper,
                    sort_keys=False,
                    allow_unicode=True,
                    width=120,
                )
            binary_handle.flush()
            os.fsync(binary_handle.fileno())
        os.replace(temporary_name, path)
        return writer.digest.hexdigest(), writer.bytes_written
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def conversion_summary(
    *,
    input_path: Path,
    output_path: Path,
    events: list[MatchingEvent],
    nonempty_lines: int,
    warnings: list[str],
    input_sha256: str,
    trigger_pattern: int,
    key_suffix: str,
    gps_utc_offset_seconds: int,
) -> dict:
    counts = [len(event.du_nanoseconds) for event in events]
    du_counts = Counter(
        du_id
        for event in events
        for du_id, _ in event.du_nanoseconds
    )
    first = min(
        events,
        key=lambda event: (
            event.gps_second,
            event.reference_nanosecond,
            event.line_number,
        ),
    )
    last = max(
        events,
        key=lambda event: (
            event.gps_second,
            event.reference_nanosecond,
            event.line_number,
        ),
    )
    reference_offsets = [
        event.reference_nanosecond
        - min(value for _, value in event.du_nanoseconds)
        for event in events
    ]
    return {
        "method": "matching_log_to_reconstruction_yaml",
        "input": str(input_path),
        "input_sha256": input_sha256,
        "output": str(output_path),
        "input_nonempty_lines": nonempty_lines,
        "events_written": len(events),
        "warnings_count": len(warnings),
        "warnings": warnings,
        "first_event_key": first.event_key(key_suffix),
        "last_event_key": last.event_key(key_suffix),
        "first_utc": utc_text(
            first.gps_second,
            first.reference_nanosecond,
            gps_utc_offset_seconds,
        ),
        "last_utc": utc_text(
            last.gps_second,
            last.reference_nanosecond,
            gps_utc_offset_seconds,
        ),
        "unique_du_count": len(du_counts),
        "du_id_min": min(du_counts),
        "du_id_max": max(du_counts),
        "antennas_per_event": {
            "min": min(counts),
            "median": statistics.median(counts),
            "max": max(counts),
        },
        "event_reference_minus_min_du_ns": {
            "min": min(reference_offsets),
            "median": statistics.median(reference_offsets),
            "max": max(reference_offsets),
        },
        "trigger_pattern_default": trigger_pattern,
        "trigger_pattern_source": "inferred_default",
        "gps_utc_offset_seconds": gps_utc_offset_seconds,
        "key_format": (
            "GPS_SECOND.REFERENCE_NANOSECOND_"
            "ZERO_BASED_SOURCE_LINE_KEY_SUFFIX"
        ),
        "reconstruction_time_field": "time",
        "time_field_source": "hardware du_nanoseconds",
    }


def convert_log(
    input_path: Path,
    output_path: Path,
    *,
    summary_path: Path,
    min_antennas: int = 5,
    trigger_pattern: int = DEFAULT_TRIGGER_PATTERN,
    key_suffix: str = "aircraft_matching_log",
    gps_utc_offset_seconds: int = DEFAULT_GPS_UTC_OFFSET_SECONDS,
    skip_invalid_lines: bool = False,
    force: bool = False,
) -> dict:
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    summary_path = summary_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"matching LOG not found: {input_path}")
    if input_path == output_path:
        raise ValueError("input LOG and output YAML must be different files")
    if input_path == summary_path:
        raise ValueError("input LOG and summary JSON must be different files")
    if output_path == summary_path:
        raise ValueError("output YAML and summary JSON must be different files")
    if min_antennas < 2:
        raise ValueError("--min-antennas must be at least 2")
    if trigger_pattern <= 0:
        raise ValueError("--trigger-pattern must be positive")
    if not KEY_SUFFIX_PATTERN.fullmatch(key_suffix):
        raise ValueError(
            "--key-suffix may contain only letters, numbers, '_', '-', and '.'"
        )
    with destination_locks((output_path, summary_path)):
        for destination in (output_path, summary_path):
            if destination.exists() and not force:
                raise FileExistsError(
                    "refusing to overwrite existing output without --force: "
                    f"{destination}"
                )

        events, warnings, nonempty_lines, input_sha256 = read_matching_log(
            input_path,
            min_antennas=min_antennas,
            skip_invalid_lines=skip_invalid_lines,
        )
        summary = conversion_summary(
            input_path=input_path,
            output_path=output_path,
            events=events,
            nonempty_lines=nonempty_lines,
            warnings=warnings,
            input_sha256=input_sha256,
            trigger_pattern=trigger_pattern,
            key_suffix=key_suffix,
            gps_utc_offset_seconds=gps_utc_offset_seconds,
        )
        output_sha256, output_bytes = atomic_write_yaml_events(
            output_path,
            events,
            source_name=input_path.name,
            key_suffix=key_suffix,
            trigger_pattern=trigger_pattern,
            gps_utc_offset_seconds=gps_utc_offset_seconds,
        )
        summary["output_sha256"] = output_sha256
        summary["output_bytes"] = output_bytes
        atomic_write_text(
            summary_path,
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        )
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Convert GPS/DU-nanosecond online matching LOG records into "
            "reconstruction-ready YAML"
        )
    )
    parser.add_argument("input", type=Path, help="Input matching .LOG path")
    parser.add_argument("--output", required=True, type=Path, help="Output YAML path")
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Summary JSON path; defaults to OUTPUT.summary.json",
    )
    parser.add_argument(
        "--min-antennas",
        type=int,
        default=5,
        help="Skip events with fewer antennas, default 5",
    )
    parser.add_argument(
        "--trigger-pattern",
        type=int,
        default=DEFAULT_TRIGGER_PATTERN,
        help="Inferred trigger mask assigned to every DU, default 1536 (XY)",
    )
    parser.add_argument(
        "--key-suffix",
        default="aircraft_matching_log",
        help="Stable source suffix appended to every event key",
    )
    parser.add_argument(
        "--gps-utc-offset",
        type=int,
        default=DEFAULT_GPS_UTC_OFFSET_SECONDS,
        help="GPS minus UTC offset in seconds, default 18",
    )
    parser.add_argument(
        "--skip-invalid-lines",
        action="store_true",
        help="Record malformed lines as warnings instead of failing",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing YAML and summary",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary_path = args.summary_out
    if summary_path is None:
        summary_path = Path(str(args.output) + ".summary.json")
    summary = convert_log(
        args.input,
        args.output,
        summary_path=summary_path,
        min_antennas=args.min_antennas,
        trigger_pattern=args.trigger_pattern,
        key_suffix=args.key_suffix,
        gps_utc_offset_seconds=args.gps_utc_offset,
        skip_invalid_lines=args.skip_invalid_lines,
        force=args.force,
    )
    print(
        f"events_written={summary['events_written']} "
        f"unique_dus={summary['unique_du_count']} "
        f"antennas_per_event="
        f"{summary['antennas_per_event']['min']}/"
        f"{summary['antennas_per_event']['median']}/"
        f"{summary['antennas_per_event']['max']} "
        f"utc={summary['first_utc']}..{summary['last_utc']} "
        f"output={summary['output']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
