"""Video frame sampling, indexing and temporal search."""

from __future__ import annotations

import io
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np

from evamm.common.utils import (
    add_seconds,
    format_axis_time,
    format_day_timestamp,
    frame_locator,
    parse_axis_time,
    parse_memory_axis_time,
    parse_timestamp,
)
from evamm.common.video import (
    FrameDecoder,
    OpenCvFrameDecoder,
    OpenCvVisualSignalAnalyzer,
    VideoClip,
    VisualSignal,
    decode_many_jpegs,
    inventory_clips,
    resize_model_jpeg,
    video_duration_seconds,
)

from .config import EMBEDDING_IMAGE_MAX_SIDE, INDEX_BATCH_SIZE

if TYPE_CHECKING:
    from PIL import Image

    from .encoder import LocalQwenVLEmbedder


@dataclass
class _Candidate:
    offset: float
    capture_offset: float
    jpeg: bytes
    signal: VisualSignal
    change: float


def _select_group(
    group: list[_Candidate],
    analyzer: OpenCvVisualSignalAnalyzer,
    threshold: float,
) -> dict[float, _Candidate]:
    usable = [candidate for candidate in group if candidate.signal.usable] or group
    representative = max(
        usable, key=lambda candidate: (candidate.signal.quality_score, candidate.capture_offset)
    )
    selected = {}
    for i in range(1, len(group)):
        change = group[i].change
        previous = group[i - 1].change
        following = group[i + 1].change if i + 1 < len(group) else 0.0
        is_peak = (
            change >= previous and change >= following and (change > previous or change > following)
        )
        if change >= threshold * 0.6 and is_peak:
            for candidate in group[i - 1 : i + 1]:
                selected.setdefault(candidate.offset, candidate)
    if not any(
        1.0 - analyzer.change(representative.signal, candidate.signal) >= 0.94
        for candidate in selected.values()
    ):
        selected[representative.offset] = representative
    return selected


def sample_index_frames(
    clip: VideoClip,
    decoder: FrameDecoder,
    *,
    candidate_fps: float,
    candidate_max_side: int,
    image_max_side: int,
    scene_change_threshold: float,
    max_visual_only_span_seconds: float,
    max_selected_gap_seconds: float,
    use_midpoint_sampling: bool,
) -> list[tuple[float, float, bytes]]:
    """Return selected offsets and embedding images."""
    duration = (
        video_duration_seconds(clip.path)
        if use_midpoint_sampling
        else float(clip.end_time - clip.start_time)
    )
    if duration is None or duration <= 0:
        raise ValueError(f"Invalid clip duration: {clip.relative_path}")
    duration = round(duration, 6)
    step = 1.0 / candidate_fps
    count = max(1, math.ceil(duration * candidate_fps))
    offsets = [
        min(duration - 0.000001, timedelta(seconds=(i + 0.5) * step).total_seconds())
        for i in range(count)
    ]
    jpegs = decode_many_jpegs(decoder, clip.path, offsets)
    if len(jpegs) != len(offsets):
        raise ValueError(f"Incomplete decoded frames: {clip.relative_path}")
    analyzer = OpenCvVisualSignalAnalyzer()
    groups: list[list[_Candidate]] = []
    group: list[_Candidate] = []
    candidates: list[_Candidate] = []
    previous = None
    for offset, jpeg in zip(offsets, jpegs):
        signal = analyzer.analyze(jpeg, candidate_max_side)
        change = analyzer.change(previous.signal, signal) if previous else 0.0
        candidate = _Candidate(round(offset, 3), offset, jpeg, signal, change)
        if group and (
            offset - group[0].capture_offset >= max_visual_only_span_seconds
            or offset - previous.capture_offset > step * 1.6
            or change >= scene_change_threshold
        ):
            groups.append(group)
            group = []
        group.append(candidate)
        candidates.append(candidate)
        previous = candidate
    if group:
        groups.append(group)
    selected = {}
    for group in groups:
        selected.update(_select_group(group, analyzer, scene_change_threshold))
    if use_midpoint_sampling and max_selected_gap_seconds > 0:
        if max_selected_gap_seconds < step:
            raise ValueError("Selected-frame gap must be at least the candidate sampling interval")
        for candidate in (candidates[0], candidates[-1]):
            selected.setdefault(candidate.offset, candidate)
        while True:
            kept = sorted(selected)
            hole = next(
                ((a, b) for a, b in zip(kept, kept[1:]) if b - a > max_selected_gap_seconds), None
            )
            if hole is None:
                break
            left, right = hole
            middle = (left + right) / 2
            choices = [c for c in candidates if left < c.offset < right]
            if not choices:
                raise ValueError("Candidate timestamps cannot satisfy selected-frame coverage")
            chosen = min(
                choices, key=lambda c: (abs(c.offset - middle), -c.signal.quality_score, c.offset)
            )
            selected[chosen.offset] = chosen
    images = {
        offset: (
            selected[offset].capture_offset,
            resize_model_jpeg(selected[offset].jpeg, image_max_side),
        )
        for offset in sorted(selected)
    }
    if not use_midpoint_sampling and max_selected_gap_seconds > 0:
        extra = []
        offset = 0.25
        while offset < duration:
            if round(offset, 3) not in images:
                extra.append(offset)
            offset += max_selected_gap_seconds
        decoded = decode_many_jpegs(decoder, clip.path, extra)
        if len(decoded) != len(extra):
            raise ValueError(f"Incomplete gap frames: {clip.relative_path}")
        images.update((round(offset, 3), (offset, jpeg)) for offset, jpeg in zip(extra, decoded))
    ordered = sorted(images)
    if max_selected_gap_seconds > 0 and any(
        right - left > max_selected_gap_seconds + 1e-3 for left, right in zip(ordered, ordered[1:])
    ):
        raise ValueError(f"Frame gap exceeds {max_selected_gap_seconds}s: {clip.relative_path}")
    return [(offset, capture, jpeg) for offset, (capture, jpeg) in images.items()]


TIME_AXIS = "day_relative"
INDEX_VERSION = 2
SEARCH_MODES = ("frame_topk", "window_max", "window_max_nms")


def frame_row(
    row_id: int, raw_ptr: str, source_time: str, time_key: float, stream_id: str, day: str | None
) -> dict[str, Any]:
    return {
        "row_id": row_id,
        "frame_id": raw_ptr,
        "raw_ptr": raw_ptr,
        "source_time": source_time,
        "time_key": time_key,
        "stream_id": stream_id,
        "day": day,
    }


def read_frame_rows(directory: Path) -> list[dict[str, Any]]:
    with (directory / "frames.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _day_time_key(value: object) -> float:
    return float(parse_timestamp(value))


def _normalize_ranges(
    raw_ranges: Sequence[Any] | None,
    *,
    prefix: str,
) -> list[tuple[float, float, str | None]] | None:
    if raw_ranges is None:
        return None
    normalized = []
    for index, item in enumerate(raw_ranges):
        if isinstance(item, Mapping):
            start, end = (
                item.get("start", item.get("start_time")),
                item.get("end", item.get("end_time")),
            )
            branch = item.get("branch_id", item.get("scope_branch", f"{prefix}-{index + 1}"))
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) == 2:
            start, end = item
            branch = f"{prefix}-{index + 1}"
        else:
            raise ValueError("ranges must be [start, end] pairs or objects with start/end")
        if start is None or end is None:
            raise ValueError("each range needs start and end")
        left = _day_time_key(start)
        right = _day_time_key(end)
        if right < left:
            raise ValueError(f"range end precedes start: {start!r} .. {end!r}")
        normalized.append((left, right, str(branch) if branch is not None else None))
    return normalized


def _branch_ranges(
    time_ranges: list[tuple[float, float, str | None]] | None,
    scope_ranges: list[tuple[float, float, str | None]] | None,
) -> list[tuple[float, float, str | None]] | None:
    if scope_ranges is None:
        return time_ranges
    if time_ranges is None:
        return scope_ranges
    result = []
    for left, right, branch in scope_ranges:
        for limit_left, limit_right, _ in time_ranges:
            start, end = max(left, limit_left), min(right, limit_right)
            if end > start:
                result.append((start, end, branch))
    return result


@dataclass(frozen=True)
class FrameTimeline:
    """Cached frame lookup tables shared by visual searches."""

    visuals: dict[str, dict[str, Any]]
    capture_times: dict[str, float]
    ordered: list[tuple[float, str]]
    times: list[float]


class FrameIndex:
    def __init__(
        self,
        directory: Path,
        meta: dict[str, Any],
        frames: list[dict[str, Any]],
        vectors: np.ndarray,
    ) -> None:
        self.directory = Path(directory)
        self.meta = meta
        self.frames = frames
        self.vectors = vectors
        self._timeline: FrameTimeline | None = None
        self._timeline_lock = Lock()

    @property
    def timeline(self) -> FrameTimeline:
        """Build a shared time lookup once, even when questions run concurrently."""
        with self._timeline_lock:
            if self._timeline is None:
                self._timeline = self._build_timeline()
            return self._timeline

    def _build_timeline(self) -> FrameTimeline:
        visuals: dict[str, dict[str, Any]] = {}
        capture_times: dict[str, float] = {}
        axis = self.meta["time_axis"]
        for row in self.frames:
            raw_ptr = row.get("raw_ptr")
            frame_id = row.get("frame_id")
            source_time = row.get("source_time")
            if not all(
                isinstance(value, str) and value for value in (raw_ptr, frame_id, source_time)
            ):
                continue
            item_id = f"FRAME_{int(row['row_id']):08d}"
            visuals[item_id] = {
                "id": item_id,
                "key": "uncaptioned original frame",
                "description": "Raw video frame candidate; no verified caption is available.",
                "start_time": source_time,
                "end_time": source_time,
                "available_at": source_time,
                "capture_time": source_time,
                "evidence_kind": "retrieved_frame_candidate",
                "raw_ptr": raw_ptr,
            }
            capture_times[item_id] = float(parse_axis_time(source_time, axis))
        ordered = sorted((stamp, key) for key, stamp in capture_times.items())
        return FrameTimeline(visuals, capture_times, ordered, [stamp for stamp, _ in ordered])

    @property
    def indexed_days(self) -> frozenset[str]:
        if self.meta.get("day") == "ALL":
            return frozenset(self.meta.get("days", ()))
        return frozenset([str(self.meta.get("day", ""))])

    @classmethod
    def load(
        cls, directory: str | Path, *, embedding_model: str | Path, time_axis: str = TIME_AXIS
    ) -> FrameIndex:
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        if meta.get("encoder", {}).get("model_id") != str(embedding_model):
            raise ValueError(
                f"Frame index at {directory} uses a different encoder. Move the old index to a backup directory before rebuilding."
            )
        version = meta.get("index_version")
        if version != INDEX_VERSION or meta.get("time_axis") != time_axis:
            raise ValueError(
                f"unsupported frame-index version/time axis: "
                f"{version!r}/{meta.get('time_axis')!r} "
                f"(expected version {INDEX_VERSION}; time axis: {time_axis})"
            )
        frames = read_frame_rows(directory)
        if time_axis == TIME_AXIS:
            for row in frames:
                row["time_key"] = _day_time_key(row["source_time"])
        vectors = np.load(directory / "vectors.npy", mmap_mode="r", allow_pickle=False)
        if vectors.ndim != 2 or vectors.dtype != np.float16:
            raise ValueError("vectors.npy must be a 2-D float16 array")
        if vectors.shape[0] != len(frames) or vectors.shape[1] != int(
            meta.get("embedding_dim", -1)
        ):
            raise ValueError("manifest/vector row count or embedding dimension mismatch")
        for expected, row in enumerate(frames):
            if row.get("row_id") != expected:
                raise ValueError(f"manifest row_id mismatch at row {expected}")
        if meta.get("day") == "ALL":
            days = meta.get("days")
            if (
                not isinstance(days, list)
                or not days
                or any(
                    not isinstance(day, str)
                    or not day.startswith("DAY")
                    or not day[3:].isdigit()
                    or int(day[3:]) < 1
                    for day in days
                )
            ):
                raise ValueError("multi-day frame index requires explicit DAYn days")
            for row in frames:
                if row.get("day") not in days:
                    raise ValueError("frame day is outside the multi-day manifest")
                if not str(row.get("source_time", "")).startswith(f"{row['day']}T"):
                    raise ValueError("frame day differs from its source timestamp")
                canonical = _day_time_key(row["source_time"])
                if not math.isclose(float(row["time_key"]), canonical, abs_tol=1e-5, rel_tol=0):
                    raise ValueError("multi-day frame time_key must use the DAY1 origin")
        return cls(directory, meta, frames, vectors)

    @classmethod
    def reusable(cls, directory: Path, expected: dict[str, Any]) -> bool:
        meta = expected.copy()
        rows = meta.pop("frames", None)
        try:
            index = cls.load(
                directory,
                embedding_model=meta["encoder"]["model_id"],
                time_axis=meta["time_axis"],
            )
            return (
                index.meta == meta and bool(index.frames) and (rows is None or index.frames == rows)
            )
        except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def _eligible_rows(
        self,
        *,
        cutoff: float,
        allowed: list[tuple[float, float, str | None]] | None,
        stream_id: str | None = None,
        day: str | None = None,
        allowed_frame_ids: set[str] | None = None,
        scope_branches: Mapping[str, Sequence[str]] | None = None,
    ) -> list[tuple[int, str | None]]:
        if allowed == []:
            return []
        wanted_stream = stream_id if stream_id is not None else self.meta.get("stream_id")
        wanted_day = day if day is not None else self.meta.get("day")
        if wanted_day == "ALL":
            wanted_day = None
        eligible = []
        for index, row in enumerate(self.frames):
            frame_id = str(row.get("raw_ptr", row.get("frame_id", "")))
            if allowed_frame_ids is not None and frame_id not in allowed_frame_ids:
                continue
            if wanted_stream and row.get("stream_id") != wanted_stream:
                continue
            if wanted_day and row.get("day") != wanted_day:
                continue
            time_key = float(row["time_key"])
            if time_key > cutoff:
                continue
            if scope_branches is not None:
                for branch in scope_branches.get(frame_id, ()):
                    branch = str(branch)
                    if allowed is None or any(
                        start <= time_key < end for start, end, _range_branch in allowed
                    ):
                        eligible.append((index, branch))
            elif allowed is None:
                eligible.append((index, None))
            else:
                for start, end, branch in allowed:
                    if start <= time_key < end:
                        eligible.append((index, branch))
        return eligible

    def search(
        self,
        query_vector: np.ndarray,
        *,
        query_time: str,
        time_ranges: Sequence[Any] | None = None,
        scope_ranges: Sequence[Any] | None = None,
        stream_id: str | None = None,
        day: str | None = None,
        allowed_frame_ids: set[str] | None = None,
        scope_branches: Mapping[str, Sequence[str]] | None = None,
        mode: str = "window_max_nms",
        top_k: int = 20,
        bucket_seconds: float = 5.0,
        nms_seconds: float = 15.0,
        chunk_size: int = 8192,
    ) -> dict[str, Any]:
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {', '.join(SEARCH_MODES)}")
        if top_k < 1 or chunk_size < 1 or bucket_seconds <= 0 or nms_seconds < 0:
            raise ValueError(
                "top_k/chunk_size must be positive; bucket_seconds positive; nms_seconds nonnegative"
            )
        query_vector = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query_vector.size != self.vectors.shape[1]:
            raise ValueError(
                f"query dimension {query_vector.size} does not match index dimension {self.vectors.shape[1]}"
            )
        norm = float(np.linalg.norm(query_vector))
        if not np.isfinite(query_vector).all() or not math.isfinite(norm) or norm <= 0:
            raise ValueError("query embedding must be finite and nonzero")
        query_vector = query_vector / norm
        timezone_text = str(self.meta["timezone"])
        cutoff = _day_time_key(query_time)
        time_bounds = _normalize_ranges(time_ranges, prefix="time")
        scope_bounds = _normalize_ranges(scope_ranges, prefix="scope")
        allowed = _branch_ranges(time_bounds, scope_bounds)
        started = time.perf_counter()
        eligible = self._eligible_rows(
            cutoff=cutoff,
            allowed=allowed,
            stream_id=stream_id,
            day=day,
            allowed_frame_ids=allowed_frame_ids,
            scope_branches=scope_branches,
        )
        if not eligible:
            return {
                "candidates": [],
                "eligible_frame_count": 0,
                "timings_seconds": {"search": time.perf_counter() - started},
            }
        rows = np.fromiter((row_id for row_id, _ in eligible), dtype=np.int64, count=len(eligible))
        scores = np.empty(len(rows), dtype=np.float32)
        score_started = time.perf_counter()
        for offset in range(0, len(rows), chunk_size):
            selected = rows[offset : offset + chunk_size]
            block = np.asarray(self.vectors[selected], dtype=np.float32)
            if not np.isfinite(block).all():
                raise ValueError("frame index contains a non-finite vector")
            scores[offset : offset + len(selected)] = block @ query_vector
        score_seconds = time.perf_counter() - score_started
        if mode == "frame_topk":
            leaders = [
                (float(score), row_id, branch, None)
                for (row_id, branch), score in zip(eligible, scores)
            ]
        else:
            best: dict[tuple[Any, ...], tuple[float, int, str | None, int]] = {}
            for (row_id, branch), score in zip(eligible, scores):
                row = self.frames[row_id]
                key = (
                    row["stream_id"],
                    row["day"],
                    branch,
                    math.floor(float(row["time_key"]) / bucket_seconds),
                )
                candidate = (float(score), row_id, branch, key[-1])
                previous = best.get(key)
                if previous is None or (candidate[0], -float(row["time_key"])) > (
                    previous[0],
                    -float(self.frames[previous[1]]["time_key"]),
                ):
                    best[key] = candidate
            leaders = list(best.values())
        leaders.sort(
            key=lambda item: (
                -item[0],
                float(self.frames[item[1]]["time_key"]),
                str(self.frames[item[1]]["frame_id"]),
            )
        )
        selected_leaders = []
        selected_by_group: dict[tuple[str, str, str | None], list[float]] = {}
        for score, row_id, branch, bucket in leaders:
            row = self.frames[row_id]
            time_key = float(row["time_key"])
            if mode == "window_max_nms":
                group = (str(row["stream_id"]), str(row["day"]), branch)
                if any(
                    abs(time_key - old) < nms_seconds for old in selected_by_group.get(group, [])
                ):
                    continue
                selected_by_group.setdefault(group, []).append(time_key)
            selected_leaders.append((score, row_id, branch, bucket))
            if scope_branches is None and len(selected_leaders) >= top_k:
                break
        if scope_branches is not None:
            # Suppress duplicates per branch before sharing frames across branches.
            branches_by_row: dict[int, set[str]] = {}
            unique = []
            for score, row_id, branch, bucket in selected_leaders:
                if row_id not in branches_by_row:
                    branches_by_row[row_id] = set()
                    unique.append((score, row_id, bucket))
                branches_by_row[row_id].add(str(branch))
            selected_leaders = [
                (score, row_id, sorted(branches_by_row[row_id]), bucket)
                for score, row_id, bucket in unique[:top_k]
            ]
        candidates = []
        for rank, (score, row_id, branch, bucket) in enumerate(selected_leaders, 1):
            row = self.frames[row_id]
            key = float(row["time_key"])
            if bucket is None:
                candidate_start = key
                candidate_end = key + 1.0 / float(self.meta["fps"])
            else:
                candidate_start = bucket * bucket_seconds
                candidate_end = (bucket + 1) * bucket_seconds
            if allowed is None:
                legal_start = (
                    0.0
                    if self.meta.get("time_axis") == "video_relative"
                    else _day_time_key(f"{row['day']}T00:00:00{timezone_text}")
                )
                legal_end = legal_start + 24 * 60 * 60
            else:
                matching = (item for item in allowed if item[0] <= key < item[1])
                legal_start, legal_end, _ = min(matching, key=lambda item: item[1] - item[0])
            start = max(candidate_start, legal_start)
            end = min(candidate_end, legal_end, cutoff)
            # Frame capture at the query cutoff is inclusive.
            if end < start:
                end = start
            candidates.append(
                {
                    "frame_id": row["frame_id"],
                    "raw_ptr": row["raw_ptr"],
                    "source_time": row["source_time"],
                    "time_key": key,
                    "window_start": str(start)
                    if self.meta.get("time_axis") == "video_relative"
                    else format_day_timestamp(start, timezone_text),
                    "window_end": str(end)
                    if self.meta.get("time_axis") == "video_relative"
                    else format_day_timestamp(end, timezone_text),
                    "score": score,
                    "rank": rank,
                    "source": "global_frame",
                    "stream_id": row["stream_id"],
                    "day": row["day"],
                    "scope_branch": branch if not isinstance(branch, list) else None,
                    **({"scope_branches": branch} if isinstance(branch, list) else {}),
                }
            )
        return {
            "candidates": candidates,
            "eligible_frame_count": len(eligible),
            "timings_seconds": {
                "score_all_eligible": score_seconds,
                "search": time.perf_counter() - started,
            },
        }


EGOLIFE_DAYS = tuple(f"DAY{i}" for i in range(1, 8))


def _encode_images(
    encoder: LocalQwenVLEmbedder,
    images: list[Image.Image],
    *,
    batch_size: int,
) -> np.ndarray:
    if not images:
        return np.empty((0, encoder.dimensions), dtype=np.float16)
    fallback_batch = max(1, batch_size // 2)
    try:
        return encoder.encode_images(images, batch_size=batch_size).astype(np.float16)
    except encoder.torch.cuda.OutOfMemoryError:
        if fallback_batch == batch_size:
            raise
        print(
            f"Frame batch {batch_size} exceeded GPU memory; retrying clip with batch {fallback_batch}.",
            flush=True,
        )
    encoder.torch.cuda.empty_cache()
    return encoder.encode_images(images, batch_size=fallback_batch).astype(np.float16)


def build_subject_frame_index(
    *,
    subject: str,
    days: Sequence[str],
    data_dir: Path,
    target_dir: Path,
    encoder: LocalQwenVLEmbedder,
    decoder: OpenCvFrameDecoder,
    timezone: str = "+08:00",
    candidate_fps: float = 2.0,
    candidate_max_side: int = 256,
    image_max_side: int = EMBEDDING_IMAGE_MAX_SIDE,
    scene_change_threshold: float = 0.28,
    max_visual_only_span_seconds: float = 10.0,
    max_selected_gap_seconds: float = 5.0,
    batch_size: int = INDEX_BATCH_SIZE,
    force: bool = False,
) -> Path:
    """Build a per-subject frame index under ``target_dir``."""
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_path = target_dir / "meta.json"
    use_midpoint_sampling = subject == "A1_JAKE"
    meta = {
        "index_version": INDEX_VERSION,
        "time_axis": TIME_AXIS,
        "day": "ALL",
        "days": list(days),
        "timezone": timezone,
        "fps": candidate_fps,
        "stream_id": subject,
        "encoder": json.loads(json.dumps(encoder.signature())),
        "embedding_dim": encoder.dimensions,
        "sampling": {
            "gap_strategy": "midpoint" if use_midpoint_sampling else "fixed_grid",
            "candidate_max_side": candidate_max_side,
            "max_side": image_max_side,
            "threshold": scene_change_threshold,
            "span": max_visual_only_span_seconds,
            "max_selected_gap_seconds": max_selected_gap_seconds,
        },
    }
    if not force and FrameIndex.reusable(target_dir, meta):
        print(f"{subject}: frame index already present at {target_dir}", flush=True)
        return target_dir

    vector_batches: list[np.ndarray] = []
    count = 0
    with TemporaryDirectory(dir=target_dir) as directory:
        temporary = Path(directory)
        rows_tmp = temporary / "frames.jsonl"
        vectors_tmp = temporary / "vectors.npy"
        with rows_tmp.open("w", encoding="utf-8") as handle:
            for day in days:
                start = float(parse_memory_axis_time(f"{day}T00:00:00{timezone}", "day_relative"))
                clips = inventory_clips(
                    data_dir / subject / day,
                    data_dir,
                    day,
                    timezone,
                    start,
                    start + 86400.0,
                    10000,
                )
                print(f"{subject} {day}: {len(clips)} clips", flush=True)
                for index, clip in enumerate(clips, 1):
                    selected = sample_index_frames(
                        clip,
                        decoder,
                        candidate_fps=candidate_fps,
                        candidate_max_side=candidate_max_side,
                        image_max_side=image_max_side,
                        use_midpoint_sampling=use_midpoint_sampling,
                        scene_change_threshold=scene_change_threshold,
                        max_visual_only_span_seconds=max_visual_only_span_seconds,
                        max_selected_gap_seconds=max_selected_gap_seconds,
                    )
                    offsets, captures, jpegs = zip(*selected)
                    from PIL import Image

                    images = [Image.open(io.BytesIO(jpeg)).convert("RGB") for jpeg in jpegs]
                    try:
                        vectors = _encode_images(encoder, images, batch_size=batch_size)
                    finally:
                        for image in images:
                            image.close()
                    if vectors.shape != (len(offsets), encoder.dimensions):
                        raise ValueError(f"Frame embedding shape mismatch: {clip.relative_path}")
                    order = sorted(range(len(offsets)), key=lambda index: round(offsets[index], 3))
                    vector_batches.append(vectors[order])
                    for position in order:
                        offset, capture = offsets[position], captures[position]
                        raw_ptr = frame_locator(clip.relative_path, offset)
                        source_time = str(
                            format_axis_time(
                                add_seconds(clip.start_time, capture),
                                "day_relative",
                                timezone,
                            )
                        )
                        row = frame_row(
                            count,
                            raw_ptr,
                            source_time,
                            float(parse_memory_axis_time(source_time, TIME_AXIS)),
                            subject,
                            day,
                        )
                        handle.write(
                            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                        )
                        count += 1
                    if index % 25 == 0 or index == len(clips):
                        print(f"{subject} {day}: {index}/{len(clips)} clips", flush=True)

        if count == 0:
            raise ValueError(f"{subject}: no frames indexed")

        matrix = np.lib.format.open_memmap(
            vectors_tmp, mode="w+", dtype=np.float16, shape=(count, encoder.dimensions)
        )
        offset = 0
        for vectors in vector_batches:
            matrix[offset : offset + len(vectors)] = vectors
            offset += len(vectors)
        matrix.flush()
        del matrix

        tmp_meta = temporary / "meta.json"
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(vectors_tmp, target_dir / "vectors.npy")
        os.replace(rows_tmp, target_dir / "frames.jsonl")
        os.replace(tmp_meta, meta_path)
    print(f"{subject}: frame index ready ({count} frames) -> {target_dir}", flush=True)
    return target_dir
