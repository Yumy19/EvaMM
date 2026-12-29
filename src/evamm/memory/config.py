"""Configuration for the public memory-construction interface."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from evamm.common.utils import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    MEMORY_TIME_AXES as TIME_AXES,
    SUBJECT_WEARERS,
    parse_memory_axis_time as parse_axis_time,
    read_json,
)

DEFAULT_ROSTER = tuple(SUBJECT_WEARERS.values())


@lru_cache(maxsize=256)
def _sync_file_sha256(path: Path, size: int, mtime_ns: int, ctime_ns: int, inode: int) -> str:
    """Avoid rehashing unchanged large Sync files for every 90s chunk.

    File size, modification/change times and inode participate in the cache
    key; the stored fingerprint still contains the actual content digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_build_settings(config) -> None:
    """Check the settings shared by collections and individual windows."""
    if config.api_mode not in {"responses", "chat_completions"}:
        raise ValueError("api_mode must be responses or chat_completions")
    allowed_efforts = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
    if (
        config.api_reasoning_effort is not None
        and config.api_reasoning_effort not in allowed_efforts
    ):
        raise ValueError("unsupported api_reasoning_effort")
    if config.api_mode == "responses" and config.api_reasoning_effort is not None:
        raise ValueError("api_reasoning_effort currently applies only to chat_completions")
    if config.api_temperature is not None and not 0 <= float(config.api_temperature) <= 2:
        raise ValueError("api_temperature must be between 0 and 2")
    if config.api_mode == "responses" and config.api_temperature is not None:
        raise ValueError("api_temperature currently applies only to chat_completions")
    if config.time_axis not in TIME_AXES:
        raise ValueError(f"time_axis must be one of {sorted(TIME_AXES)}, got {config.time_axis!r}")
    if config.evidence_presentation not in {"json", "timeline"}:
        raise ValueError("evidence_presentation must be json or timeline")
    if not math.isfinite(config.scene_uniform_fps) or config.scene_uniform_fps <= 0:
        raise ValueError("scene_uniform_fps must be finite and positive")
    if (
        config.adaptive_threshold <= 0
        or config.min_content_val < 0
        or config.adaptive_window_width < 1
    ):
        raise ValueError("invalid AdaptiveDetector parameters")
    if config.max_side < 0:
        raise ValueError("max_side must be non-negative")
    if config.event_boundary_seconds < 0:
        raise ValueError("event_boundary_seconds must be non-negative")
    if config.event_dialogue_context_seconds < 0:
        raise ValueError("event_dialogue_context_seconds must be non-negative")
    if config.event_continuation_max_seconds <= 0:
        raise ValueError("event_continuation_max_seconds must be positive")


@dataclass(frozen=True)
class BuildConfig:
    data_dir: Path
    output_dir: Path
    work_dir: Path
    start_time: str = field(kw_only=True)
    end_time: str = field(kw_only=True)
    subject_id: str = "A1_JAKE"
    scope_id: str = "A1_JAKE_DAY1"
    scope_day: str = "DAY1"
    timezone: str = "+08:00"
    time_axis: str = "day_relative"
    wearer_identity: str | None = "Jake"
    roster: tuple[str, ...] = DEFAULT_ROSTER
    source_video: Path | None = None
    source_subtitles: Path | None = None
    event_instructions: str | None = None
    aliases: dict[str, str] | None = None
    annotation_mask_ranges: tuple[tuple[str, str], ...] = ()
    max_video_files: int | None = None
    max_frames: int | None = None
    adaptive_sampling: bool = True
    adaptive_threshold: float = 3.0
    min_content_val: float = 15.0
    adaptive_window_width: int = 2
    scene_uniform_fps: float = 2.0
    candidate_max_side: int = 512
    # Resize model inputs while preserving the original JPEG for retrieval.
    max_side: int = 512
    # Use the same overlap on both sides of a window boundary.
    event_boundary_seconds: float = 5.0
    event_dialogue_context_seconds: float = 30.0
    # Close long Events after processing the current window.
    event_continuation_max_seconds: float = 180.0
    image_detail: str = "high"
    evidence_presentation: str = "timeline"
    model: str = DEFAULT_MODEL
    api_base_url: str | None = None
    api_mode: str = "chat_completions"
    api_reasoning_effort: str | None = None
    api_temperature: float | None = None
    prior_frontier: tuple[dict[str, Any], ...] = ()
    is_final_window: bool = True
    request_timeout_seconds: int = 900
    force: bool = False

    def __post_init__(self) -> None:
        if self.aliases is None:
            object.__setattr__(
                self,
                "aliases",
                dict.fromkeys(("I", "me", "myself", "我"), self.wearer_identity)
                if self.wearer_identity is not None
                else {},
            )
        if self.api_mode == "chat_completions" and self.api_temperature is None:
            object.__setattr__(self, "api_temperature", 1.0)

    def as_json(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("data_dir", "output_dir", "work_dir"):
            data[key] = str(data[key])
        for key in ("source_video", "source_subtitles", "event_instructions"):
            if data[key] is None:
                data.pop(key)
            elif isinstance(data[key], Path):
                data[key] = str(data[key])
        return data

    def fingerprint(self) -> str:
        relevant = self.as_json()
        relevant.pop("force", None)
        relevant["sync_source_sha256"] = self.sync_source_sha256()
        if self.source_video is not None:
            relevant["media_source"] = self.media_source_fingerprint()
        payload = json.dumps(relevant, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def media_source_fingerprint(self) -> dict[str, Any]:
        """Track explicit media and subtitle changes across resumed windows."""
        if self.source_video is None:
            return {}
        stat = self.source_video.stat()
        result: dict[str, Any] = {
            "adapter": "standalone_video_srt_v1",
            "video": str(self.source_video),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
        }
        if self.source_subtitles is not None:
            stat = self.source_subtitles.stat()
            result["subtitles"] = {
                "path": str(self.source_subtitles),
                "sha256": _sync_file_sha256(
                    self.source_subtitles,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    stat.st_ino,
                ),
            }
        return result

    def sync_source_sha256(self) -> dict[str, str]:
        """Return hashes for the default EgoLife Sync source files.

        The result is deliberately keyed by a dataset-relative path. This
        makes the value portable in manifests while retaining enough
        provenance to distinguish two Sync files with identical contents but
        different source locations.
        """

        if self.source_video is not None:
            return {}
        hashes: dict[str, str] = {}
        for path in self.sync_paths:
            if not path.exists():
                continue
            stat = path.stat()
            digest = _sync_file_sha256(
                path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino
            )
            try:
                key = path.relative_to(self.data_dir).as_posix()
            except ValueError:
                key = path.as_posix()
            hashes[key] = digest
        return hashes

    def validate(self) -> None:
        validate_build_settings(self)
        start_value, end_value = self.interval
        if start_value >= end_value:
            raise ValueError("start_time must be earlier than end_time")
        if self.wearer_identity is not None and self.wearer_identity not in self.roster:
            raise ValueError("wearer_identity must be present in roster")
        if self.source_subtitles is not None and self.source_video is None:
            raise ValueError("source_subtitles requires source_video")
        if self.source_video is not None:
            if self.time_axis != "video_relative":
                raise ValueError("standalone source_video requires video_relative time")
            relative = self.source_video.absolute().relative_to(self.data_dir.absolute())
            if ".." in relative.parts:
                raise ValueError("source_video must stay within data_dir")
            if not self.source_video.is_file():
                raise FileNotFoundError(self.source_video)
            if self.source_subtitles is not None and not self.source_subtitles.is_file():
                raise FileNotFoundError(self.source_subtitles)
        if self.event_instructions is not None and not self.event_instructions.strip():
            raise ValueError("event_instructions must be non-empty when supplied")
        if not isinstance(self.is_final_window, bool):
            raise ValueError("is_final_window must be boolean")
        if not self.adaptive_sampling and self.max_frames is None:
            raise ValueError("non-adaptive sampling requires max_frames")
        if self.image_detail not in {"low", "high", "auto"}:
            raise ValueError("image_detail must be low, high, or auto")
        if self.candidate_max_side <= 0:
            raise ValueError("candidate_max_side must be positive")
        for mask_start, mask_end in self.annotation_mask_intervals:
            if mask_start >= mask_end:
                raise ValueError("annotation mask start must be earlier than end")

    @property
    def interval(self) -> tuple[float, float]:
        return _parse_interval(self, self.start_time, self.end_time)

    @property
    def annotation_mask_intervals(self) -> tuple[tuple[float, float], ...]:
        return tuple(
            _parse_interval(self, start, end) for start, end in self.annotation_mask_ranges
        )

    @property
    def sync_dir(self) -> Path:
        """Default synchronized EgoLife annotation directory."""

        return self.data_dir / "EgoLifeCap" / "Sync"

    @property
    def sync_prefix(self) -> str:
        """Dataset subject/day prefix used by Sync filenames."""

        return f"{self.video_dir.parent.name}_{self.scope_day}"

    @property
    def sync_paths(self) -> list[Path]:
        """All matching Sync JSON files, or an empty list when unavailable."""

        if not self.sync_dir.exists():
            return []
        return sorted(self.sync_dir.glob(f"{self.sync_prefix}_*.json"))

    @property
    def video_dir(self) -> Path:
        return self.data_dir / self.subject_id / self.scope_day


# Multi-range collection configuration


@dataclass(frozen=True)
class RangeSpec:
    start_time: str
    end_time: str


@dataclass(frozen=True)
class CollectionConfig:
    data_dir: Path
    output_dir: Path
    work_dir: Path
    ranges: tuple[RangeSpec, ...]
    subject_id: str = "A1_JAKE"
    scope_id: str = "A1_JAKE_DAY1"
    scope_day: str = "DAY1"
    timezone: str = "+08:00"
    time_axis: str = "day_relative"
    wearer_identity: str | None = "Jake"
    roster: tuple[str, ...] = DEFAULT_ROSTER
    source_video: Path | None = None
    source_subtitles: Path | None = None
    event_instructions: str | None = None
    annotation_mask_ranges: tuple[tuple[str, str], ...] = ()
    # Window boundaries do not define Event boundaries.
    max_chunk_minutes: float = 1.5
    short_tail_merge_seconds: float = 0.0
    align_transcript_windows: bool = False
    chunk_namespace: str = "chunks"
    adaptive_sampling: bool = True
    adaptive_threshold: float = 3.0
    min_content_val: float = 15.0
    adaptive_window_width: int = 2
    scene_uniform_fps: float = 2.0
    candidate_max_side: int = 512
    max_side: int = 512
    event_boundary_seconds: float = 5.0
    event_dialogue_context_seconds: float = 30.0
    event_continuation_max_seconds: float = 180.0
    image_detail: str = "low"
    evidence_presentation: str = "timeline"
    model: str = DEFAULT_MODEL
    api_base_url: str | None = None
    api_mode: str = "chat_completions"
    api_reasoning_effort: str | None = None
    api_temperature: float | None = None
    request_timeout_seconds: int = 900
    force: bool = False

    def __post_init__(self) -> None:
        if self.api_mode == "chat_completions" and self.api_temperature is None:
            object.__setattr__(self, "api_temperature", 1.0)

    def validate(self) -> None:
        validate_build_settings(self)
        if not self.ranges:
            raise ValueError("at least one coarse range is required")
        if not math.isfinite(self.max_chunk_minutes) or self.max_chunk_minutes <= 0:
            raise ValueError("max_chunk_minutes must be finite and positive")
        if self.short_tail_merge_seconds < 0:
            raise ValueError("short_tail_merge_seconds must be non-negative")
        if not isinstance(self.align_transcript_windows, bool):
            raise ValueError("align_transcript_windows must be boolean")
        if self.source_video is not None and self.align_transcript_windows:
            raise ValueError(
                "standalone subtitles use fixed windows with cue-end assignment; disable align_transcript_windows"
            )
        if not self.chunk_namespace or "/" in self.chunk_namespace or ".." in self.chunk_namespace:
            raise ValueError("chunk_namespace must be one safe path component")
        previous_end: float | None = None
        for item in self.ranges:
            start, end = self.range_interval(item)
            if start >= end:
                raise ValueError(f"invalid range {item}")
            if previous_end is not None and start < previous_end:
                raise ValueError("coarse ranges must be sorted and non-overlapping")
            previous_end = end

    def range_interval(self, item: RangeSpec) -> tuple[float, float]:
        return _parse_interval(self, item.start_time, item.end_time)


def _parse_interval(
    config: BuildConfig | CollectionConfig, start: str, end: str
) -> tuple[float, float]:
    def parse(value: str) -> float:
        if config.time_axis == "day_relative":
            value = f"{config.scope_day}T{value}{config.timezone}"
        return parse_axis_time(value, config.time_axis)

    return parse(start), parse(end)


# Shared dataset-build CLI and configuration helpers


def add_common_build_arguments(parser: argparse.ArgumentParser, default_config: str) -> None:
    """Register common configuration, service, and concurrency flags for memory builds."""
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(default_config),
        help="Memory configuration (default: %(default)s).",
    )
    parser.add_argument("--data-dir", type=Path, help="Override the prepared dataset directory.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--workers", type=int, help="Override the worker count in the configuration."
    )
    parser.add_argument("--model", default=os.getenv("EVAMM_MODEL") or None)
    parser.add_argument("--api-base-url", "--base-url", dest="api_base_url")


def load_build_config(
    args: argparse.Namespace,
    *,
    env_dataset_var: str,
    default_dataset_dir: str,
) -> tuple[dict[str, Any], int]:
    """Load a dataset build JSON config and apply environment / CLI overrides."""
    master = read_json(args.config)
    collection = dict(master["collection"])
    if args.model is not None:
        collection["model"] = args.model
    elif not collection.get("model"):
        collection["model"] = os.getenv("EVAMM_MODEL") or DEFAULT_MODEL
    collection["api_base_url"] = (
        args.api_base_url
        or collection.get("api_base_url")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_API_BASE_URL
    )
    master["collection"] = collection
    master["data_dir"] = str(
        Path(
            args.data_dir
            or os.getenv(env_dataset_var)
            or master.get("data_dir")
            or Path.cwd() / default_dataset_dir
        ).expanduser()
    )
    workers = args.workers if args.workers is not None else int(master.get("max_concurrency", 8))
    if workers < 1:
        raise ValueError("workers must be positive")
    return master, workers
