"""Single-window memory construction and sequential multi-window continuation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter, sleep
from typing import Any

from evamm.common.llm import ResponsesJsonClient, ResponsesRequestError, TokenBudget
from evamm.common.prompts import EGOLIFE_MEMORY_PROMPT
from evamm.common.utils import (
    StageCache,
    add_seconds,
    content_hash,
    day_clock,
    format_axis_time,
    is_placeholder_fine_event,
    is_time_only_event_text,
    log_build,
    normalize_event_stage_data,
    parse_memory_axis_time as parse_axis_time,
    parse_video_range_locator,
    read_json,
    seconds_between,
    write_json,
)
from evamm.common.video import (
    FrameDecoder,
    OpenCvFrameDecoder,
    SampledFrame,
    adaptive_sample_frames,
    sample_boundary_frames,
    sample_frames,
)
from evamm.datasets.egolife import load_egolife_source, load_sync_rows
from evamm.datasets.videomme import load_video_source

from .config import BuildConfig, CollectionConfig
from .events import JsonGenerator, build_event_schema, build_events_from_evidence
from .evidence import EvidenceItem, EvidenceWindow, caption_evidence_items, make_evidence_window
from .schema import make_event_memory

EVENT_BUILDER_VERSION = 43
# Rebuild Event publications without invalidating model checkpoints.
EVENT_PUBLICATION_VERSION = 7
FINE_EVENT_PROMPT_HASH = content_hash(
    {
        "instructions": EGOLIFE_MEMORY_PROMPT,
        "fine_event_schema": build_event_schema(),
    }
)


def fine_event_prompt_hash(instructions: str | None = None) -> str:
    if instructions is not None:
        return content_hash(
            {
                "instructions": instructions,
                "fine_event_schema": build_event_schema(),
            }
        )
    return FINE_EVENT_PROMPT_HASH


def evidence_presentation_version(mode: str) -> int:
    """Invalidate changed timeline inputs without rebuilding unchanged JSON runs."""

    return 2 if mode == "timeline" else 1


def has_current_note_checkpoint(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    debug = data.get("debug")
    published = debug.get("published_event_evidence_note") if isinstance(debug, dict) else None
    events = data.get("events")
    frontier = data.get("open_event_frontier")
    return (
        isinstance(events, list)
        and isinstance(frontier, list)
        and isinstance(published, dict)
        and all(
            isinstance(event, dict) and isinstance(published.get(event.get("id")), list)
            for event in events
        )
        and all(
            isinstance(event, dict) and isinstance(event.get("evidence_note"), list)
            for event in frontier
        )
    )


def _event_inputs(
    config: BuildConfig,
    overlap: tuple[EvidenceItem, ...] | None,
    dialogue: tuple[EvidenceItem, ...],
) -> dict[str, Any]:
    def context_hash(items: tuple[EvidenceItem, ...]) -> str:
        records = []
        for item in items:
            record = asdict(item)
            if item.image is not None:
                record["image"] = hashlib.sha256(item.image).hexdigest()
            records.append(record)
        return content_hash(records)

    return {
        "event_builder_version": EVENT_BUILDER_VERSION,
        "fine_event_prompt_hash": fine_event_prompt_hash(config.event_instructions),
        "evidence_presentation": config.evidence_presentation,
        "evidence_presentation_version": evidence_presentation_version(
            config.evidence_presentation
        ),
        "source_config_fingerprint": config.fingerprint(),
        "dialogue_context_item_ids": [item.id for item in dialogue],
        "dialogue_context_hash": context_hash(dialogue),
        "event_overlap_hash": context_hash(overlap or ()),
    }


def _event_checkpoint_matches(data: Any, inputs: dict[str, Any]) -> bool:
    return (
        has_current_note_checkpoint(data)
        and all(data.get(key) == value for key, value in inputs.items())
        and not any(
            is_time_only_event_text(row.get("text", ""))
            for field in ("events", "open_event_frontier")
            for row in data.get(field, [])
            if isinstance(row, dict)
        )
    )


def _backup_incompatible_event_checkpoints(
    stage_dir: Path,
    inputs: dict[str, Any],
    *,
    output_dir: Path | None = None,
) -> Path | None:
    """Preserve stale checkpoints and their published one-window results."""
    path = stage_dir / "multimodal.json"
    backed_up_stages = []
    if path.exists():
        record = read_json(path)
        if (
            isinstance(record, dict)
            and record.get("status") == "complete"
            and not _event_checkpoint_matches(record.get("data"), inputs)
        ):
            backed_up_stages.append(path)

    incompatible = bool(backed_up_stages)
    published_paths: list[Path] = []
    if output_dir is not None:
        manifest_path = output_dir / "build_manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            if not isinstance(manifest, dict) or any(
                manifest.get(key) != value for key, value in inputs.items()
            ):
                incompatible = True
        if incompatible:
            published_paths = [
                output_dir / name
                for name in (
                    "memory.json",
                    "build_manifest.json",
                )
                if (output_dir / name).exists()
            ]
    if not incompatible:
        return None

    backups_dir = stage_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    backup_dir = Path(mkdtemp(prefix=f"event-protocol-{stamp}-", dir=backups_dir))
    for path in backed_up_stages:
        path.replace(backup_dir / path.name)
    if published_paths:
        published_dir = backup_dir / "published"
        published_dir.mkdir()
        for path in published_paths:
            path.replace(published_dir / path.name)
    log_build(
        "checkpoint",
        status="backup",
        files=",".join(path.name for path in backed_up_stages + published_paths),
        destination=backup_dir,
        reason="incompatible_protocol_or_prior_context",
    )
    return backup_dir


@dataclass(frozen=True)
class _WindowResult:
    caption_count: int
    transcript_count: int
    frame_count: int
    sampling_span_count: int
    cache_hit: bool
    overlap: tuple[EvidenceItem, ...]


def _publish_timestamp(config: BuildConfig, value: Any) -> str | float:
    parsed = parse_axis_time(value, config.time_axis)
    return format_axis_time(parsed, config.time_axis, config.timezone)


def _event_boundary_anchor_items(
    config: BuildConfig,
    boundary_frames: dict[str, SampledFrame],
) -> tuple[EvidenceItem, ...]:
    """Use cached exact head/tail frames for Event boundary continuity."""

    if config.event_boundary_seconds <= 0:
        return ()

    roles: list[tuple[str, str]] = []
    if config.prior_frontier:
        roles.append(("event_boundary_head", "head"))
    if not config.is_final_window:
        roles.append(("event_boundary_tail", "tail"))

    anchors: list[EvidenceItem] = []
    for sequence_id, role in roles:
        frame = boundary_frames.get(role)
        if frame is None:
            continue
        timestamp = parse_axis_time(frame.source_time, config.time_axis)
        end_time = add_seconds(timestamp, 0.000001)
        anchors.append(
            EvidenceItem(
                id=f"boundary:{sequence_id}:{frame.frame_id}",
                start_time=str(format_axis_time(timestamp, config.time_axis, config.timezone)),
                end_time=str(format_axis_time(end_time, config.time_axis, config.timezone)),
                modality="frame",
                raw_ptr=frame.frame_id,
                image=frame.jpeg,
                sequence_id=sequence_id,
            )
        )
    return tuple(anchors)


def _with_event_boundary_anchors(
    current: EvidenceWindow,
    anchors: tuple[EvidenceItem, ...],
) -> EvidenceWindow:
    if not anchors:
        return current
    existing_ids = {item.id for item in current.evidence_items}
    added = tuple(item for item in anchors if item.id not in existing_ids)
    if not added:
        return current
    return EvidenceWindow(
        scope_id=current.scope_id,
        start_time=current.start_time,
        end_time=current.end_time,
        evidence_items=(*current.evidence_items, *added),
        prior_frontier=current.prior_frontier,
        is_final_window=current.is_final_window,
        derived_hints=current.derived_hints,
        boundary_context_ids=tuple(
            dict.fromkeys([*current.boundary_context_ids, *(item.id for item in added)])
        ),
        dialogue_context_items=current.dialogue_context_items,
        current_start_time=current.current_start_time,
    )


def _event_overlap_window(
    config: BuildConfig,
    current: EvidenceWindow,
    overlap_items: tuple[EvidenceItem, ...] | None,
) -> EvidenceWindow:
    """Attach previous boundary context and preserve its source provenance."""

    if not overlap_items:
        return current
    interval_start, _ = config.interval
    tail_start = add_seconds(interval_start, -config.event_boundary_seconds)
    current_by_id = {item.id: item for item in current.evidence_items}
    boundary_items: list[EvidenceItem] = []
    for item in overlap_items:
        item_start = parse_axis_time(item.start_time, config.time_axis)
        item_end = parse_axis_time(item.end_time, config.time_axis)
        if item_end <= tail_start or item_start >= interval_start:
            continue
        clipped_start = max(item_start, tail_start)
        clipped_end = min(item_end, interval_start)
        if clipped_end <= clipped_start:
            continue

        current_copy = current_by_id.get(item.id)
        if current_copy is not None:
            current_end = min(
                parse_axis_time(current_copy.end_time, config.time_axis),
                add_seconds(interval_start, config.event_boundary_seconds),
            )
            if current_end > interval_start:
                clipped_end = current_end

        boundary_items.append(
            replace(
                item,
                start_time=str(format_axis_time(clipped_start, config.time_axis, config.timezone)),
                end_time=str(format_axis_time(clipped_end, config.time_axis, config.timezone)),
            )
        )
    if not boundary_items:
        return current

    boundary_ids = {item.id for item in boundary_items}
    fresh_current = [item for item in current.evidence_items if item.id not in boundary_ids]
    all_items = (*boundary_items, *fresh_current)
    window_start = min(parse_axis_time(item.start_time, config.time_axis) for item in all_items)
    return EvidenceWindow(
        scope_id=current.scope_id,
        start_time=str(format_axis_time(window_start, config.time_axis, config.timezone)),
        end_time=current.end_time,
        evidence_items=all_items,
        prior_frontier=current.prior_frontier,
        is_final_window=current.is_final_window,
        derived_hints=current.derived_hints,
        boundary_context_ids=tuple(
            dict.fromkeys([*current.boundary_context_ids, *(item.id for item in boundary_items)])
        ),
        dialogue_context_items=current.dialogue_context_items,
        current_start_time=current.current_start_time or current.start_time,
    )


def _next_event_overlap_items(
    config: BuildConfig,
    current: EvidenceWindow,
) -> tuple[EvidenceItem, ...]:
    """Return only this chunk's raw right-edge evidence for the next chunk."""

    if config.is_final_window or config.event_boundary_seconds <= 0:
        return ()
    _, interval_end = config.interval
    cutoff = add_seconds(interval_end, -config.event_boundary_seconds)
    return tuple(
        item
        for item in current.evidence_items
        if parse_axis_time(item.end_time, config.time_axis) > cutoff
    )


def _build_window(
    config: BuildConfig,
    *,
    generator: JsonGenerator,
    decoder: FrameDecoder,
    event_overlap_items: tuple[EvidenceItem, ...],
    dialogue_context_items: tuple[EvidenceItem, ...],
) -> _WindowResult:
    """Checkpoint one window and carry its boundary observations into the next."""
    config.validate()
    inputs = _event_inputs(config, event_overlap_items, dialogue_context_items)
    config.work_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    cache = StageCache(config.work_dir / "stages", config.force)

    load_source = load_video_source if config.source_video is not None else load_egolife_source
    captions, transcripts, clips = load_source(config)

    interval_start, interval_end = config.interval
    sampling_started = perf_counter()
    if config.adaptive_sampling or not captions:
        frames, sampling_spans = adaptive_sample_frames(
            clips,
            interval_start,
            interval_end,
            decoder,
            scene_uniform_fps=config.scene_uniform_fps,
            adaptive_threshold=config.adaptive_threshold,
            min_content_val=config.min_content_val,
            adaptive_window_width=config.adaptive_window_width,
            candidate_max_side=config.candidate_max_side,
        )
    else:
        frames = sample_frames(
            clips,
            interval_start,
            interval_end,
            config.max_frames,
            decoder,
            candidate_max_side=config.candidate_max_side,
        )
        sampling_spans = []

    boundary_frames = sample_boundary_frames(
        clips,
        interval_start,
        interval_end,
        decoder,
        candidate_max_side=config.candidate_max_side,
    )
    log_build(
        "sampling",
        status="complete",
        day=config.scope_day,
        elapsed=perf_counter() - sampling_started,
        window=f"{config.start_time}/{config.end_time}",
        frames=len(frames),
    )

    current_evidence_window = make_evidence_window(
        scope_id=config.scope_id,
        start_time=str(_publish_timestamp(config, interval_start)),
        end_time=str(_publish_timestamp(config, interval_end)),
        captions=[*captions, *transcripts],
        frames=frames,
        prior_frontier=config.prior_frontier,
        is_final_window=config.is_final_window,
        dialogue_context_items=dialogue_context_items,
    )
    current_evidence_window = _with_event_boundary_anchors(
        current_evidence_window,
        _event_boundary_anchor_items(config, boundary_frames),
    )
    evidence_window = _event_overlap_window(config, current_evidence_window, event_overlap_items)
    next_event_overlap = _next_event_overlap_items(config, current_evidence_window)

    event_data = cache.load_checkpoint("multimodal")
    if not _event_checkpoint_matches(event_data, inputs):
        event_data = None
    event_cache_hit = event_data is not None
    if event_data is None:
        _backup_incompatible_event_checkpoints(
            cache.stage_dir, inputs, output_dir=config.output_dir
        )
        try:
            events, open_frontier, event_debug = build_events_from_evidence(
                config, evidence_window, generator
            )
            event_data = {
                **inputs,
                "events": events,
                # Overlap is input context only.
                "captions": captions,
                "transcripts": transcripts,
                "open_event_frontier": open_frontier,
                "debug": event_debug,
            }
            event_data = normalize_event_stage_data(event_data, identity=config.wearer_identity)
            cache.save_checkpoint("multimodal", event_data)
        except Exception as exc:
            cache.save_checkpoint_failure("multimodal", exc)
            raise

    event_data = normalize_event_stage_data(event_data, identity=config.wearer_identity)
    return _WindowResult(
        caption_count=len(event_data["captions"]),
        transcript_count=len(transcripts),
        frame_count=len(frames),
        sampling_span_count=len(sampling_spans),
        cache_hit=event_cache_hit,
        overlap=next_event_overlap,
    )


# Multi-window sequence orchestration

_CHUNK_RETRY_ATTEMPTS = 4
_CHUNK_RETRY_BACKOFF_SECONDS = 2.0


def _run_chunk_with_retries(
    label: str,
    operation: Any,
    *,
    day: str = "-",
    range_label: str = "-",
    chunk: str = "-",
) -> Any:
    """Retry one chunk in place without rewinding the enclosing range."""

    for attempt in range(1, _CHUNK_RETRY_ATTEMPTS):
        try:
            return operation()
        except ResponsesRequestError:
            # The API client already retries transient request failures.
            raise
        except (RuntimeError, OSError) as exc:
            delay = _CHUNK_RETRY_BACKOFF_SECONDS * attempt
            log_build(
                "event",
                status="retry",
                day=day,
                range_label=range_label,
                chunk=chunk,
                task=label,
                attempt=f"{attempt}/{_CHUNK_RETRY_ATTEMPTS}",
                backoff=f"{delay:.1f}s",
                error=exc,
            )
            sleep(delay)
    return operation()


@dataclass(frozen=True)
class CollectionResult:
    event_memory_path: Path
    manifest_path: Path
    chunk_count: int
    event_count: int
    segment_caption_count: int
    token_usage: int
    stopped_early: bool
    stop_reason: str | None


def _publish_collection_time(config: CollectionConfig, value: float) -> str | float:
    return format_axis_time(value, config.time_axis, config.timezone)


def _chunk_config_time(config: CollectionConfig, value: float) -> str:
    if config.time_axis == "video_relative":
        return f"{float(value):.6f}"
    return day_clock(float(value), config.timezone)


def chunk_tag(config: CollectionConfig, start: float, end: float) -> str:
    def safe(value: float) -> str:
        return (
            _chunk_config_time(config, value)
            .replace(":", "")
            .replace(".", "_")
            .replace("+", "_")
            .replace("-", "")
        )

    return f"{safe(start)}_{safe(end)}"


def _publish_event_times(config: CollectionConfig, events: list[dict[str, Any]]) -> None:
    """Convert internal stage timestamps to the collection's public axis."""

    for event in events:
        for field in ("start_time", "end_time", "available_at"):
            value = event.get(field)
            if value is not None:
                event[field] = _publish_collection_time(
                    config, parse_axis_time(value, config.time_axis)
                )
        source, _, _ = parse_video_range_locator(event["raw_ptr"])
        event["raw_ptr"] = (
            f"video-range://{source}#start={event['start_time']}&end={event['end_time']}"
        )


def chunk_ranges(config: CollectionConfig) -> list[tuple[int, float, float]]:
    """Plan stable windows; optionally leave a crossing transcript intact."""
    limit = config.max_chunk_minutes * 60
    chunks: list[tuple[int, float, float]] = []
    for item in config.ranges:
        cursor, end = config.range_interval(item)
        transcript_spans: list[tuple[float, float]] = []
        if config.align_transcript_windows:
            source_config = event_chunk_config(
                config, cursor, end, prior_frontier=(), final_window=True
            )
            transcript_spans = sorted(
                (
                    (
                        parse_axis_time(row["start_time"], config.time_axis),
                        parse_axis_time(row["end_time"], config.time_axis),
                    )
                    for row in load_sync_rows(source_config)
                    if row["source_kind"] == "transcript"
                ),
                key=lambda span: span[0],
            )
        range_chunks: list[tuple[float, float]] = []
        while cursor < end:
            chunk_end = min(add_seconds(cursor, limit), end)
            if config.align_transcript_windows and chunk_end < end:
                # Extend across overlapping utterances without crossing the range end.
                for source_start, source_end in transcript_spans:
                    if source_start >= chunk_end:
                        break
                    if source_start < chunk_end < source_end <= end:
                        chunk_end = source_end
            range_chunks.append((cursor, chunk_end))
            cursor = chunk_end

        if len(range_chunks) >= 2 and config.short_tail_merge_seconds > 0:
            tail_start, tail_end = range_chunks[-1]
            tail_seconds = seconds_between(tail_end, tail_start)
            if 0 < tail_seconds < config.short_tail_merge_seconds and tail_seconds < limit:
                previous_start, _ = range_chunks[-2]
                range_chunks[-2] = (previous_start, tail_end)
                range_chunks.pop()

        for start, chunk_end in range_chunks:
            chunks.append((len(chunks), start, chunk_end))
    return chunks


def event_stage_path(chunk_work_dir: Path) -> Path:
    return chunk_work_dir / "stages" / "multimodal.json"


def _read_event_stage(
    path: Path,
    *,
    evidence_presentation: str = "timeline",
    instructions: str | None = None,
) -> dict[str, Any]:
    """Read the Event checkpoint for a completed window."""

    record = read_json(path)
    if not isinstance(record, dict):
        raise ValueError(f"Event stage must be a JSON object: {path}")
    if record.get("status") != "complete":
        raise ValueError(f"Event stage is not complete: {path}")
    data = record["data"]
    if not has_current_note_checkpoint(data):
        raise ValueError(f"Event stage does not contain current Note checkpoint data: {path}")
    if (
        data.get("event_builder_version") != EVENT_BUILDER_VERSION
        or data.get("fine_event_prompt_hash") != fine_event_prompt_hash(instructions)
        or data.get("evidence_presentation", "json") != evidence_presentation
        or data.get("evidence_presentation_version", 1)
        != evidence_presentation_version(evidence_presentation)
    ):
        raise ValueError(f"Event stage builder version or prompt is stale: {path}")
    if any(
        is_time_only_event_text(row.get("text", ""))
        for field in ("events", "open_event_frontier")
        for row in data.get(field, [])
        if isinstance(row, dict)
    ):
        raise ValueError(f"Event stage contains a time-only Fine Event; rebuild: {path}")
    frontier = data.get("open_event_frontier", [])
    if not isinstance(frontier, list):
        raise ValueError(f"Event stage frontier must be an array: {path}")
    return data


def fine_event_settings(config: CollectionConfig) -> dict[str, Any]:
    """Semantic/runtime settings that must match to reuse finalized Fine Events."""

    settings = {
        "event_builder_version": EVENT_BUILDER_VERSION,
        "fine_event_prompt_hash": fine_event_prompt_hash(config.event_instructions),
        "model": config.model,
        "api_mode": config.api_mode,
        "endpoint_hash": content_hash(config.api_base_url),
        "api_reasoning_effort": config.api_reasoning_effort,
        "api_temperature": config.api_temperature,
        "image_detail": config.image_detail,
        "adaptive_sampling": config.adaptive_sampling,
        "subject_id": config.subject_id,
        "scope_id": config.scope_id,
        "scope_day": config.scope_day,
        "time_axis": config.time_axis,
        "timezone": config.timezone,
        "sampling_strategy": "scene_uniform",
        "adaptive_threshold": config.adaptive_threshold,
        "min_content_val": config.min_content_val,
        "adaptive_window_width": config.adaptive_window_width,
        "scene_uniform_algorithm_version": 4,
        "scene_uniform_fps": config.scene_uniform_fps,
        "candidate_max_side": config.candidate_max_side,
        "max_side": config.max_side,
        "event_boundary_seconds": config.event_boundary_seconds,
        "event_dialogue_context_seconds": config.event_dialogue_context_seconds,
        "align_transcript_windows": config.align_transcript_windows,
        "event_continuation_max_seconds": config.event_continuation_max_seconds,
        "wearer_identity": config.wearer_identity,
        "roster": list(config.roster),
        "annotation_mask_ranges": [list(row) for row in config.annotation_mask_ranges],
    }
    start, end = config.range_interval(config.ranges[0])
    source = event_chunk_config(config, start, end, prior_frontier=(), final_window=True)
    if config.source_video is not None:
        settings["media_source"] = source.media_source_fingerprint()
    else:
        settings["sync_sha256"] = source.sync_source_sha256()
    if config.evidence_presentation != "json":
        settings["evidence_presentation"] = config.evidence_presentation
        settings["evidence_presentation_version"] = evidence_presentation_version(
            config.evidence_presentation
        )
    return settings


def event_chunk_config(
    config: CollectionConfig,
    start: float,
    end: float,
    *,
    prior_frontier: tuple[dict[str, Any], ...],
    final_window: bool,
) -> BuildConfig:
    """Build the exact per-chunk Event config used for cache identity."""

    tag = chunk_tag(config, start, end)
    return BuildConfig(
        data_dir=config.data_dir,
        output_dir=config.work_dir / config.chunk_namespace / tag,
        work_dir=config.work_dir / config.chunk_namespace / tag,
        subject_id=config.subject_id,
        scope_id=f"{config.scope_id}_{tag}",
        scope_day=config.scope_day,
        timezone=config.timezone,
        time_axis=config.time_axis,
        wearer_identity=config.wearer_identity,
        roster=config.roster,
        source_video=config.source_video,
        source_subtitles=config.source_subtitles,
        event_instructions=config.event_instructions,
        annotation_mask_ranges=config.annotation_mask_ranges,
        start_time=_chunk_config_time(config, start),
        end_time=_chunk_config_time(config, end),
        max_video_files=int(math.ceil(seconds_between(end, start) / 30)) + 3,
        max_frames=None,
        adaptive_sampling=config.adaptive_sampling,
        adaptive_threshold=config.adaptive_threshold,
        min_content_val=config.min_content_val,
        adaptive_window_width=config.adaptive_window_width,
        scene_uniform_fps=config.scene_uniform_fps,
        candidate_max_side=config.candidate_max_side,
        max_side=config.max_side,
        event_boundary_seconds=config.event_boundary_seconds,
        event_dialogue_context_seconds=config.event_dialogue_context_seconds,
        event_continuation_max_seconds=config.event_continuation_max_seconds,
        image_detail=config.image_detail,
        evidence_presentation=config.evidence_presentation,
        model=config.model,
        api_base_url=config.api_base_url,
        api_mode=config.api_mode,
        api_reasoning_effort=config.api_reasoning_effort,
        api_temperature=config.api_temperature,
        prior_frontier=prior_frontier,
        is_final_window=final_window,
        request_timeout_seconds=config.request_timeout_seconds,
        force=config.force,
    )


def _next_dialogue_context(
    config: CollectionConfig,
    end: float,
    stage: dict[str, Any],
    previous: tuple[EvidenceItem, ...],
    *,
    final_window: bool,
) -> tuple[EvidenceItem, ...]:
    """Carry complete raw text, not clipped boundary items, across adjacent chunks."""

    seconds = config.event_dialogue_context_seconds
    if final_window or seconds <= 0:
        return ()
    cutoff = add_seconds(end, -seconds)
    previous_and_current = [
        *previous,
        *caption_evidence_items(
            [
                *stage.get("captions", []),
                *stage.get("transcripts", []),
            ]
        ),
    ]
    # Adjacent files can repeat annotations at their shared boundary.
    by_id = {item.id: item for item in previous_and_current}
    ordered = sorted(
        (
            item
            for item in by_id.values()
            if parse_axis_time(item.end_time, config.time_axis) > cutoff
            and parse_axis_time(item.end_time, config.time_axis) <= end
            and item.modality in {"caption", "transcript"}
        ),
        key=lambda item: (
            parse_axis_time(item.start_time, config.time_axis),
            parse_axis_time(item.end_time, config.time_axis),
            item.id,
        ),
    )
    seen: set[tuple[str, str, str, str]] = set()
    result: list[EvidenceItem] = []
    for item in ordered:
        signature = (item.modality, item.start_time, item.end_time, item.text)
        if signature in seen:
            continue
        seen.add(signature)
        result.append(item)
    return tuple(result)


def build_collection(
    config: CollectionConfig,
    *,
    progress_range_indices: tuple[int, ...] | None = None,
    generator: JsonGenerator | None = None,
    decoder: FrameDecoder | None = None,
) -> CollectionResult:
    """Build one continuous Event stream over configured observation ranges."""

    config.validate()
    progress_scope = config.scope_day if config.time_axis == "day_relative" else config.scope_id
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.work_dir.mkdir(parents=True, exist_ok=True)
    budget = TokenBudget(config.work_dir / "token_usage.json")
    generator = generator or ResponsesJsonClient(
        budget,
        base_url=config.api_base_url,
        api_mode=config.api_mode,
        reasoning_effort=config.api_reasoning_effort,
        temperature=config.api_temperature,
        timeout_seconds=config.request_timeout_seconds,
    )
    decoder = decoder or OpenCvFrameDecoder()
    events: list[dict[str, Any]] = []

    event_overlap: tuple[EvidenceItem, ...] = ()
    dialogue_context: tuple[EvidenceItem, ...] = ()
    chunk_records: list[dict[str, Any]] = []
    caption_count = 0
    open_frontier_count = 0
    prior_frontier: tuple[dict[str, Any], ...] = ()

    if progress_range_indices is None:
        progress_range_indices = tuple(range(len(config.ranges)))
    if len(progress_range_indices) != len(config.ranges):
        raise ValueError("progress_range_indices must match configured ranges")

    range_intervals = [config.range_interval(item) for item in config.ranges]
    chunks = chunk_ranges(config)
    for chunk_position, (index, start, end) in enumerate(chunks):
        local_range_index = next(
            position
            for position, (range_start, range_end) in enumerate(range_intervals)
            if range_start <= start and end <= range_end
        )
        progress_range_index = progress_range_indices[local_range_index]

        if chunk_position > 0 and chunks[chunk_position - 1][2] < start:
            prior_frontier = ()
            event_overlap = ()
            dialogue_context = ()

        final_window = chunk_position == len(chunks) - 1 or (
            chunk_position + 1 < len(chunks) and chunks[chunk_position + 1][1] > end
        )
        chunk_config = event_chunk_config(
            config,
            start,
            end,
            prior_frontier=prior_frontier,
            final_window=final_window,
        )
        chunk_started = perf_counter()

        def build_current_chunk() -> _WindowResult:
            return _build_window(
                chunk_config,
                generator=generator,
                decoder=decoder,
                event_overlap_items=event_overlap,
                dialogue_context_items=dialogue_context,
            )

        label = (
            f"event {progress_scope} range={progress_range_index:03d} "
            f"chunk={chunk_position + 1}/{len(chunks)}"
        )
        chunk_label = f"{chunk_position + 1}/{len(chunks)}"
        range_label = f"{progress_range_index:03d}"
        log_build(
            "event",
            day=progress_scope,
            range_label=range_label,
            chunk=chunk_label,
            status="start",
        )
        result = _run_chunk_with_retries(
            label,
            build_current_chunk,
            day=progress_scope,
            range_label=range_label,
            chunk=chunk_label,
        )

        event_overlap = () if final_window else result.overlap
        stage_path = event_stage_path(chunk_config.work_dir)
        event_stage = _read_event_stage(
            stage_path,
            evidence_presentation=config.evidence_presentation,
            instructions=config.event_instructions,
        )
        dialogue_context = _next_dialogue_context(
            config, end, event_stage, dialogue_context, final_window=final_window
        )
        chunk_events = [
            event for event in event_stage["events"] if not is_placeholder_fine_event(event)
        ]
        caption_count += result.caption_count
        prior_frontier = tuple(dict(row) for row in event_stage.get("open_event_frontier", []))
        open_frontier_count = len(prior_frontier)
        events.extend(chunk_events)
        chunk_records.append(
            {
                "index": index,
                "start_time": _publish_collection_time(config, start),
                "end_time": _publish_collection_time(config, end),
                "retained_frames": result.frame_count,
                "events": len(chunk_events),
                "captions": result.caption_count,
                "transcripts": result.transcript_count,
                "sampling_span_count": result.sampling_span_count,
                "event_overlap_items": len(event_overlap),
                "open_event_frontier_count": open_frontier_count,
                "stage": str(stage_path),
            }
        )
        event_elapsed = perf_counter() - chunk_started
        log_build(
            "event",
            day=progress_scope,
            range_label=range_label,
            chunk=chunk_label,
            status="checkpoint" if result.cache_hit else "complete",
            elapsed=event_elapsed,
            frames=chunk_records[-1]["retained_frames"],
            fine=len(chunk_events),
            frontier=open_frontier_count,
        )

    if not chunk_records:
        raise RuntimeError("collection produced no completed chunks")

    events.sort(key=lambda row: (parse_axis_time(row["start_time"], config.time_axis), row["id"]))
    _publish_event_times(config, events)
    scope = {
        "time_axis": config.time_axis,
        "timezone": config.timezone,
        "covered_ranges": [
            {"start_time": row["start_time"], "end_time": row["end_time"]} for row in chunk_records
        ],
    }
    if config.time_axis == "day_relative":
        scope["day"] = config.scope_day
    event_memory = make_event_memory(
        scope_id=config.scope_id,
        scope=scope,
        wearer_identity=config.wearer_identity,
        roster=config.roster,
        events=events,
    )
    event_memory_path = config.output_dir / "event_memory.json"
    manifest_path = config.output_dir / "build_manifest.json"
    complete = not prior_frontier
    stop_reason = None if complete else "Unresolved events after the final window"
    write_json(event_memory_path, event_memory)
    write_json(
        manifest_path,
        {
            "schema_version": "1.0",
            "memory_type": "event",
            "mode": "events",
            "time_axis": config.time_axis,
            "scope_id": config.scope_id,
            "requested_coarse_ranges": [
                {
                    "start_time": (
                        f"{config.scope_day}T{item.start_time}{config.timezone}"
                        if config.time_axis == "day_relative"
                        else item.start_time
                    ),
                    "end_time": (
                        f"{config.scope_day}T{item.end_time}{config.timezone}"
                        if config.time_axis == "day_relative"
                        else item.end_time
                    ),
                }
                for item in config.ranges
            ],
            "covered_ranges": event_memory["scope"]["covered_ranges"],
            "processing_chunks": chunk_records,
            "complete": complete,
            "stop_reason": stop_reason,
            "models": {"event": config.model},
            "event_builder_version": EVENT_BUILDER_VERSION,
            "event_publication_version": EVENT_PUBLICATION_VERSION,
            "fine_event_settings": fine_event_settings(config),
            "event_boundary": {
                "seconds": config.event_boundary_seconds,
                "continuation": "strict_one_to_one",
            },
            "event_continuation": {
                "close_after_window_duration_seconds": config.event_continuation_max_seconds,
                "boundary_evidence": "explicit_per_event_near_either_side",
            },
            "token_usage": budget.summary(),
            "artifacts": {"event_memory": event_memory_path.name},
            "checkpoint": {
                "open_event_frontier_count": open_frontier_count,
                "open_event_frontier": list(prior_frontier),
                "event_stages": [row.get("stage") for row in chunk_records if row.get("stage")],
                "caption_count": caption_count,
            },
        },
    )
    return CollectionResult(
        event_memory_path=event_memory_path,
        manifest_path=manifest_path,
        chunk_count=len(chunk_records),
        event_count=len(events),
        segment_caption_count=caption_count,
        token_usage=budget.total_tokens,
        stopped_early=not complete,
        stop_reason=stop_reason,
    )
