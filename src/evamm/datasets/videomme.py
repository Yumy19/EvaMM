"""Read a single Video-MME video and its subtitle track."""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evamm.common.utils import stable_id, subtitle_rows, video_locator
from evamm.common.video import VideoClip, video_duration_seconds

if TYPE_CHECKING:
    from evamm.memory.config import BuildConfig


@lru_cache(maxsize=32)
def _duration(path: Path, size: int, mtime_ns: int, ctime_ns: int) -> float:
    seconds = video_duration_seconds(path)
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Cannot read video duration: {path}")
    return seconds


def video_duration(path: Path) -> float:
    stat = path.stat()
    return round(_duration(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns), 6)


def load_video_source(
    config: BuildConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[VideoClip]]:
    """Load completed subtitle cues; defer crossing cues until their end window."""
    path = config.source_video
    if path is None:
        raise ValueError("Explicit source_video is required")
    relative = path.relative_to(config.data_dir).as_posix()
    duration = video_duration(path)
    start, end = config.interval
    if end > duration + 0.001:
        raise ValueError(f"Requested interval exceeds video duration: {end} > {duration}")
    clip = VideoClip(path, relative, 0.0, duration, "video_relative", config.timezone)
    rows = []
    if config.source_subtitles is not None:
        for cue in subtitle_rows(config.source_subtitles):
            cue_end = min(cue["end"], duration)
            if cue["start"] >= cue_end or not start < cue_end <= end:
                continue
            rows.append(
                {
                    "id": stable_id(
                        "TRN", relative, cue["index"], cue["start"], cue["end"], cue["text"]
                    ),
                    "type": "transcript",
                    "source_kind": "transcript",
                    "start_time": str(cue["start"]),
                    "end_time": str(cue_end),
                    "text": cue["text"],
                    "raw_text": cue["raw_text"],
                    "raw_start": cue["start"],
                    "raw_end": cue["original_end"],
                    "source_file": str(config.source_subtitles),
                    "source_row_index": cue["index"],
                    "raw_ptr": video_locator(relative, cue["start"]),
                }
            )
    rows.sort(key=lambda row: (float(row["start_time"]), float(row["end_time"]), row["id"]))
    return [], rows, [clip]
