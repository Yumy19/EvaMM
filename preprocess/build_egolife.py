#!/usr/bin/env python3
"""Build and merge daily EgoLife memories for one or all six wearers."""

from __future__ import annotations

import argparse
import json
import re
from datetime import time as dt_time
from pathlib import Path
from typing import Any

from evamm.common.utils import SUBJECT_WEARERS, normalize_memory_artifact, read_json, write_json
from evamm.common.video import video_duration_seconds
from evamm.memory.build import ParallelBuildResult, build_parallel_memories_global
from evamm.memory.config import (
    CollectionConfig,
    RangeSpec,
    add_common_build_arguments,
    load_build_config,
)
from evamm.memory.evidence import attach_evidence_note_memory, merge_event_evidence_indexes
from evamm.memory.schema import MEMORY_SCHEMA_VERSION, merge_event_memories


def _clock_iso(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    rem = seconds - h * 3600 - m * 60
    s = int(rem)
    us = round((rem - s) * 1_000_000)
    if us == 1_000_000:
        s += 1
        us = 0
    return dt_time(h % 24, m, s, us).isoformat(timespec="microseconds").rstrip("0").rstrip(".")


def ranges_from_videos(
    data_dir: Path,
    subject_id: str,
    scope_day: str,
    *,
    adjacency_tolerance_seconds: float = 1.0,
) -> tuple[RangeSpec, ...]:
    """Discover gap-separated continuous ranges from EgoLife source videos."""
    video_dir = data_dir / subject_id / scope_day
    pattern = re.compile(
        rf"^{re.escape(scope_day)}_{re.escape(subject_id)}_"
        r"(?P<hms>\d{6})(?P<centis>\d{2})\.mp4$"
    )
    videos: list[tuple[Path, float]] = []
    for path in sorted(video_dir.glob(f"{scope_day}_{subject_id}_*.mp4")):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        hms = match["hms"]
        start = (
            int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6]) + int(match["centis"]) / 100
        )
        videos.append((path, start))
    if not videos:
        raise ValueError(f"no videos found for {subject_id} {scope_day}: {video_dir}")

    nominal: list[tuple[float, Path, float]] = []
    first_path, first_start = videos[0]
    range_start = first_start
    range_end = first_start + 30.0
    last_path, last_start = first_path, first_start
    for path, start in videos[1:]:
        if start <= range_end + adjacency_tolerance_seconds:
            range_end = max(range_end, start + 30.0)
            last_path, last_start = path, start
        else:
            nominal.append((range_start, last_path, last_start))
            range_start, range_end = start, start + 30.0
            last_path, last_start = path, start
    nominal.append((range_start, last_path, last_start))

    ranges: list[RangeSpec] = []
    for start, final_path, final_start in nominal:
        duration = video_duration_seconds(final_path)
        if duration is None or duration <= 0:
            duration = 30.0
        ranges.append(RangeSpec(_clock_iso(start), _clock_iso(final_start + duration)))
    return tuple(ranges)


def _clock_seconds(value: str) -> float:
    parsed = dt_time.fromisoformat(value)
    return parsed.hour * 3600 + parsed.minute * 60 + parsed.second + parsed.microsecond / 1_000_000


def _manifest_clock(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.split("T", 1)[1] if "T" in value else value
    try:
        parsed = dt_time.fromisoformat(text).replace(tzinfo=None)
    except ValueError:
        return None
    return parsed.isoformat(timespec="microseconds").rstrip("0").rstrip(".")


def _reuse_stable_range_specs(
    work_dir: Path,
    discovered: tuple[RangeSpec, ...],
    *,
    tolerance_seconds: float = 5.0,
) -> tuple[RangeSpec, ...]:
    segment_dir = work_dir / "multimodal"
    stable = list(discovered)
    for index, spec in enumerate(discovered):
        path = segment_dir / f"range_{index:03d}" / "artifacts" / "build_manifest.json"
        try:
            manifest = read_json(path)
            if not isinstance(manifest, dict) or manifest.get("complete") is not True:
                continue
            row = manifest["requested_coarse_ranges"][0]
            start = _manifest_clock(row["start_time"])
            end = _manifest_clock(row["end_time"])
            if start is None or end is None:
                continue
            if (
                abs(_clock_seconds(start) - _clock_seconds(spec.start_time)) <= 1.0
                and abs(_clock_seconds(end) - _clock_seconds(spec.end_time)) <= tolerance_seconds
            ):
                stable[index] = RangeSpec(start, end)
        except (OSError, TypeError, ValueError, KeyError, IndexError):
            continue
    return tuple(stable)


def _day_config(master: dict[str, Any], day: str, *, force: bool) -> CollectionConfig:
    data_dir = Path(master["data_dir"])
    output_dir = Path(master["output_dir"])
    work_dir = Path(master["work_dir"])
    values = dict(master["collection"])
    subject_id = str(values.get("subject_id", "A1_JAKE"))
    ranges = _reuse_stable_range_specs(
        work_dir / day,
        ranges_from_videos(data_dir, subject_id, day),
    )
    values.update(
        {
            "data_dir": data_dir,
            "output_dir": output_dir / day,
            "work_dir": work_dir / day,
            "ranges": ranges,
            "scope_day": day,
            "scope_id": f"{subject_id}_{day}_V3",
            "time_axis": "day_relative",
            "force": force or bool(values.get("force", False)),
        }
    )
    return CollectionConfig(**values)


def _merge_all_days(master: dict[str, Any], days: list[str]) -> dict[str, str]:
    output_dir = Path(master["output_dir"])
    subject_id = str(master["collection"].get("subject_id", "A1_JAKE"))
    scope_id = f"{subject_id}_{days[0]}_{days[-1]}_V3"
    required = ("event_memory.json", "event_evidence_index.json")
    missing = [
        str(output_dir / day / filename)
        for day in days
        for filename in required
        if not (output_dir / day / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Refusing incomplete all-days publication; missing " + ", ".join(missing[:4])
        )
    target = output_dir / "all_days"
    target.mkdir(parents=True, exist_ok=True)

    event_memory = merge_event_memories(
        [read_json(output_dir / day / "event_memory.json") for day in days],
        scope_id=scope_id,
    )
    event_path = target / "event_memory.json"
    write_json(event_path, event_memory)

    memory = normalize_memory_artifact(
        {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "scope_id": scope_id,
            "scope": event_memory["scope"],
            "wearer_identity": event_memory["wearer_identity"],
            "roster": event_memory["roster"],
            "events": event_memory["events"],
        }
    )
    evidence_index = merge_event_evidence_indexes(
        event_memory,
        [read_json(output_dir / day / "event_evidence_index.json") for day in days],
    )
    memory = attach_evidence_note_memory(memory, evidence_index)
    memory_path = target / "memory.json"
    write_json(memory_path, memory)
    evidence_path = target / "event_evidence_index.json"
    write_json(evidence_path, evidence_index)
    return {
        "event_memory": str(event_path),
        "memory": str(memory_path),
        "event_evidence_index": str(evidence_path),
    }


def _result_payload(result: ParallelBuildResult) -> dict[str, Any]:
    return {
        "event_memory": str(result.event_memory_path),
        "memory": str(result.memory_path),
        "event_count": result.event_count,
        "total_token_usage": result.event_token_usage,
    }


def _build_subject(args: argparse.Namespace, subject: str | None) -> None:
    master, workers = load_build_config(
        args, env_dataset_var="EVAMM_EGOLIFE_DIR", default_dataset_dir="data/EgoLife"
    )
    if subject is not None:
        collection = dict(master["collection"])
        collection["subject_id"] = subject
        collection["wearer_identity"] = SUBJECT_WEARERS[subject]
        master["collection"] = collection
        master["output_dir"] = f"outputs/egolife/{subject}/memory"
        master["work_dir"] = f"outputs/egolife/{subject}/checkpoints"
    days = [str(day) for day in master["days"]]
    if not days:
        raise ValueError("days must not be empty")
    configs = {day: _day_config(master, day, force=args.force) for day in days}
    results = build_parallel_memories_global(configs, max_workers=workers)
    merged = _merge_all_days(master, days)
    print(
        json.dumps(
            {
                "days": {day: _result_payload(results[day]) for day in days},
                "all_days": merged,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_build_arguments(parser, "configs/egolife.json")
    parser.add_argument(
        "--subject",
        choices=[*sorted(SUBJECT_WEARERS), "ALL"],
        default=None,
        help="EgoLife subject, or ALL for the six Ego-R1 Bench wearers.",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    subjects = SUBJECT_WEARERS if args.subject == "ALL" else [args.subject]
    for subject in subjects:
        _build_subject(args, subject)


if __name__ == "__main__":
    main(parse_args())
