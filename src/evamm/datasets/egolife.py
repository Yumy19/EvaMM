"""Read EgoLife Sync annotations and locate their source clips."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from evamm.common.utils import (
    format_axis_time,
    parse_memory_axis_time as parse_axis_time,
    read_json,
    stable_id,
)
from evamm.common.video import VideoClip, attach_raw_locators, inventory_clips

if TYPE_CHECKING:
    from evamm.memory.config import BuildConfig


def _sync_seconds(value: int | str) -> int:
    """Convert an EgoLife HHMMSS clock to seconds since midnight."""
    clock = str(value).strip()
    if not clock.isdecimal():
        raise ValueError(f"Invalid Sync clock: {value!r}")
    hour, mmss = divmod(int(clock), 10000)
    minute, second = divmod(mmss, 100)
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"Invalid Sync clock: {value!r}")
    return hour * 3600 + minute * 60 + second


def load_sync_rows(config: BuildConfig) -> list[dict[str, Any]]:
    """Select overlapping rows before building references and formatting timestamps."""
    start, end = config.interval
    masks = config.annotation_mask_intervals
    origin = 0.0
    if config.time_axis == "day_relative":
        origin = parse_axis_time(f"{config.scope_day}T00:00:00{config.timezone}", config.time_axis)
    rows = []
    for path in config.sync_paths:
        source_file = path.relative_to(config.data_dir).as_posix()
        for block_index, block in enumerate(read_json(path)):
            video_file = block["video_file"]
            for row_index, source_row in enumerate(block.get("data", [])):
                kind = source_row.get("type")
                if kind not in {"caption", "transcript"}:
                    continue
                row_start = origin + _sync_seconds(source_row["start"])
                row_end = origin + _sync_seconds(source_row["end"])
                if row_end < row_start:
                    raise ValueError(
                        f"Sync row ends before it starts in {path} at {block_index}:{row_index}"
                    )
                if row_end == row_start:
                    row_end += 0.000001
                if row_start >= end or row_end <= start:
                    continue
                if any(row_start < right and row_end > left for left, right in masks):
                    continue
                text = source_row["text"]
                if not isinstance(text, str):
                    raise TypeError(f"Sync row text must be a string in {path}")
                prefix = "CAP" if kind == "caption" else "TRN"
                source_position = f"{block_index}:{row_index}"
                row_id = stable_id(
                    prefix,
                    config.subject_id,
                    config.scope_day,
                    kind,
                    source_file,
                    video_file,
                    source_position,
                )
                rows.append(
                    {
                        "id": row_id,
                        "type": kind,
                        "source_kind": kind,
                        "start_time": format_axis_time(
                            row_start, config.time_axis, config.timezone
                        ),
                        "end_time": format_axis_time(row_end, config.time_axis, config.timezone),
                        "text": text,
                        "raw_start": source_row["start"],
                        "raw_end": source_row["end"],
                        "source_file": source_file,
                        "sync_file": path.name,
                        "source_video_file": video_file,
                        "video_file": video_file,
                        "source_block_index": block_index,
                        "source_row_index": row_index,
                        "source_line_index": row_index,
                        "source_position": source_position,
                    }
                )
    return sorted(
        rows,
        key=lambda row: (
            parse_axis_time(row["start_time"], config.time_axis),
            parse_axis_time(row["end_time"], config.time_axis),
            row["source_file"],
            row["source_video_file"],
            row["source_block_index"],
            row["source_row_index"],
        ),
    )


def load_egolife_source(
    config: BuildConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[VideoClip]]:
    start, end = config.interval
    clips = inventory_clips(
        config.video_dir,
        config.data_dir,
        config.scope_day,
        config.timezone,
        start,
        end,
        config.max_video_files,
        time_axis=config.time_axis,
    )
    rows = load_sync_rows(config)
    attach_raw_locators(rows, clips)
    captions = [row for row in rows if row["source_kind"] == "caption"]
    transcripts = [row for row in rows if row["source_kind"] == "transcript"]
    return captions, transcripts, clips
