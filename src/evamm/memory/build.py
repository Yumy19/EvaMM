"""Multimodal Fine Event construction with cross-window continuation."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

from evamm.common.utils import (
    content_hash,
    format_axis_time,
    is_time_only_event_text,
    log_build,
    normalize_memory_artifact,
    parse_memory_axis_time as parse_axis_time,
    read_json,
    write_json,
)

from .config import CollectionConfig, RangeSpec
from .evidence import (
    attach_evidence_note_memory,
    build_event_evidence_index,
    validate_event_evidence_index,
)
from .schema import MEMORY_SCHEMA_VERSION, merge_event_memories, validate_event_memory
from .sequence import (
    EVENT_BUILDER_VERSION,
    EVENT_PUBLICATION_VERSION,
    build_collection,
    chunk_ranges,
    chunk_tag,
    event_stage_path,
    fine_event_settings,
)


@dataclass(frozen=True)
class EventBuildResult:
    path: Path
    range_count: int
    chunk_count: int
    event_count: int
    token_usage: int


@dataclass(frozen=True)
class ParallelBuildResult:
    event_memory_path: Path
    memory_path: Path
    event_count: int
    event_token_usage: int


def _event_segments(
    config: CollectionConfig,
) -> list[tuple[int, tuple[RangeSpec, ...]]]:
    """Group configured ranges by actual observation continuity.

    A configured range is an execution hint, not a semantic boundary. Touching
    ranges share one streaming Event builder; only a real gap
    starts a new segment.
    """

    segments: list[list[RangeSpec]] = []
    previous_end: float | None = None
    for spec in config.ranges:
        start, end = config.range_interval(spec)
        if not segments or previous_end is None or start > previous_end:
            segments.append([spec])
        else:
            segments[-1].append(spec)
        previous_end = end if previous_end is None else max(previous_end, end)
    return [(index, tuple(items)) for index, items in enumerate(segments)]


def _event_segment_config(
    config: CollectionConfig,
    segment_index: int,
    specs: tuple[RangeSpec, ...],
) -> CollectionConfig:
    if len(specs) == 1:
        name = f"range_{segment_index:03d}"
    else:
        safe_start = specs[0].start_time.replace(":", "").replace("+", "_").replace(".", "_")
        safe_end = specs[-1].end_time.replace(":", "").replace("+", "_").replace(".", "_")
        name = f"segment_{segment_index:03d}_{safe_start}_{safe_end}"
    segment_dir = config.work_dir / "multimodal" / name
    return replace(
        config,
        output_dir=segment_dir / "artifacts",
        work_dir=segment_dir,
        ranges=specs,
    )


def _same_time_ranges(
    actual: Any,
    expected: list[dict[str, str | float]],
) -> bool:
    """Compare native range boundaries."""

    if not isinstance(actual, list) or len(actual) != len(expected):
        return False
    for current, target in zip(actual, expected):
        if not isinstance(current, dict):
            return False
        for key in ("start_time", "end_time"):
            left, right = current.get(key), target[key]
            if left != right:
                return False
    return True


def _load_cached_event_base(
    config: CollectionConfig,
    manifest_name: str,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, str | float]]] | None:
    """Validate the fields common to published Event cache formats."""

    if config.force:
        return None
    output = config.output_dir / "event_memory.json"
    manifest_path = config.output_dir / manifest_name
    if not output.exists() or not manifest_path.exists():
        return None
    try:
        memory = read_json(output)
        manifest = read_json(manifest_path)
        validate_event_memory(memory)
        if manifest.get("event_publication_version") != EVENT_PUBLICATION_VERSION:
            return None
        if any(is_time_only_event_text(event.get("text", "")) for event in memory["events"]):
            return None
        expected_chunks = _published_chunk_ranges(config)
        if (
            manifest.get("complete") is not True
            or memory.get("scope_id") != config.scope_id
            or not _same_time_ranges(memory.get("scope", {}).get("covered_ranges"), expected_chunks)
            or manifest.get("event_builder_version") != EVENT_BUILDER_VERSION
            or manifest.get("fine_event_settings") != fine_event_settings(config)
        ):
            return None
        return memory, manifest, expected_chunks
    except (KeyError, OSError, TypeError, ValueError):
        return None


def _load_cached_event_range(
    config: CollectionConfig,
    index: int,
    specs: tuple[RangeSpec, ...],
) -> tuple[int, dict[str, Any], int, int] | None:
    """Reuse a complete Event range artifact when its chunk coverage matches."""

    range_config = _event_segment_config(config, index, specs)
    loaded = _load_cached_event_base(range_config, "build_manifest.json")
    if loaded is None:
        return None
    memory, manifest, expected_chunks = loaded
    try:
        if not _same_time_ranges(manifest.get("covered_ranges"), expected_chunks):
            return None
        chunks = manifest.get("processing_chunks")
        if chunks and len(chunks) != len(expected_chunks):
            return None
        token_usage = manifest.get("token_usage", {})
        if not isinstance(token_usage, dict):
            token_usage = {}
        return (
            index,
            memory,
            int(token_usage.get("total_tokens", 0)),
            len(expected_chunks),
        )
    except (KeyError, OSError, TypeError, ValueError):
        return None


def _load_cached_event_result(
    config: CollectionConfig,
) -> EventBuildResult | None:
    """Reuse Event artifacts from an unchanged publication."""

    loaded = _load_cached_event_base(config, "event_build_manifest.json")
    if loaded is None:
        return None
    memory, manifest, expected_chunks = loaded
    output = config.output_dir / "event_memory.json"
    try:
        evidence_path = config.output_dir / "event_evidence_index.json"
        if (
            manifest.get("requested_range_count") != len(config.ranges)
            or manifest.get("range_count") != len(config.ranges)
            or manifest.get("chunk_count") != len(expected_chunks)
        ):
            return None
        evidence_index = read_json(evidence_path)
        validate_event_evidence_index(evidence_index, memory)
        if evidence_index.get("event_memory_fingerprint") != content_hash(memory):
            return None
        return EventBuildResult(
            output,
            len(config.ranges),
            len(expected_chunks),
            len(memory["events"]),
            int(manifest.get("token_usage", 0)),
        )
    except (KeyError, OSError, TypeError, ValueError):
        return None


def _range_progress_label(
    config: CollectionConfig,
    specs: tuple[RangeSpec, ...],
) -> str:
    indices = [config.ranges.index(spec) for spec in specs]
    if not indices:
        return "range=?"
    if len(indices) == 1:
        return f"range={indices[0]:03d}"
    return f"range={indices[0]:03d}-{indices[-1]:03d}"


def _build_event_segment(
    config: CollectionConfig,
    segment_index: int,
    specs: tuple[RangeSpec, ...],
) -> tuple[int, dict[str, Any], int, int]:
    """Build or reuse one true continuous Event observation segment."""

    progress_range_indices = tuple(config.ranges.index(spec) for spec in specs)
    progress_label = _range_progress_label(config, specs).removeprefix("range=")
    segment_started = perf_counter()
    log_build(
        "event",
        day=config.scope_day,
        range_label=progress_label,
        status="prepare",
        spans=len(specs),
    )
    cached = _load_cached_event_range(config, segment_index, specs)
    if cached is not None:
        log_build(
            "event",
            day=config.scope_day,
            range_label=progress_label,
            status="cache_hit",
            elapsed=perf_counter() - segment_started,
            chunks=cached[3],
        )
        return cached

    segment_config = _event_segment_config(config, segment_index, specs)
    existing_manifest = segment_config.output_dir / "build_manifest.json"
    if existing_manifest.exists() and not config.force:
        previous = read_json(existing_manifest)
        if (
            isinstance(previous, dict)
            and previous.get("event_builder_version") != EVENT_BUILDER_VERSION
        ):
            raise ValueError(
                f"Older Event range publication exists at {existing_manifest}; "
                "use a separate work/output directory for the current memory format."
            )
    log_build(
        "event",
        day=config.scope_day,
        range_label=progress_label,
        status="resume",
        elapsed=perf_counter() - segment_started,
    )
    result = build_collection(
        segment_config,
        progress_range_indices=progress_range_indices,
    )
    if result.stopped_early:
        raise RuntimeError(
            f"Event segment {segment_index} stopped early: {result.stop_reason or 'unknown reason'}"
        )
    return (
        segment_index,
        read_json(result.event_memory_path),
        result.token_usage,
        result.chunk_count,
    )


def _event_stage_paths(config: CollectionConfig) -> list[Path]:
    """Return the exact Event chunk checkpoints belonging to this build."""

    paths: list[Path] = []
    for segment_index, specs in _event_segments(config):
        segment_config = _event_segment_config(config, segment_index, specs)
        for _, start, end in chunk_ranges(segment_config):
            tag = chunk_tag(segment_config, start, end)
            path = event_stage_path(segment_config.work_dir / segment_config.chunk_namespace / tag)
            if path.exists():
                paths.append(path)
    return paths


def _publish_event_evidence_index(
    config: CollectionConfig,
    memory: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    index = build_event_evidence_index(memory, _event_stage_paths(config))
    validate_event_evidence_index(index, memory)
    path = config.output_dir / "event_evidence_index.json"
    write_json(path, index)
    return path, index


def _assemble_event_memory(
    config: CollectionConfig,
    rows: list[tuple[int, dict[str, Any], int, int]],
    *,
    max_workers: int,
) -> EventBuildResult:
    """Publish Event memory and its retrieval evidence index."""

    config.output_dir.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda row: row[0])
    memory = merge_event_memories(
        [row[1] for row in rows],
        scope_id=config.scope_id,
    )
    range_token_usage = sum(row[2] for row in rows)
    chunk_count = sum(row[3] for row in rows)
    expected_chunks = _published_chunk_ranges(config)
    if (
        len(rows) != len(_event_segments(config))
        or chunk_count != len(expected_chunks)
        or not _same_time_ranges(memory["scope"]["covered_ranges"], expected_chunks)
    ):
        raise RuntimeError("Event ranges are incomplete; refusing publication")

    validate_event_memory(memory)
    output = config.output_dir / "event_memory.json"
    write_json(output, memory)

    manifest_path = config.output_dir / "event_build_manifest.json"
    base_manifest: dict[str, Any] = {
        "memory_type": "event",
        "complete": False,
        "event_complete": True,
        "requested_range_count": len(config.ranges),
        "range_count": len(config.ranges),
        "stream_segment_count": len(rows),
        "expected_chunk_count": len(chunk_ranges(config)),
        "chunk_count": chunk_count,
        "event_count": len(memory["events"]),
        "event_builder_version": EVENT_BUILDER_VERSION,
        "event_publication_version": EVENT_PUBLICATION_VERSION,
        "fine_event_settings": fine_event_settings(config),
        "total_worker_concurrency": max_workers,
        "token_usage": range_token_usage,
        "range_token_usage": range_token_usage,
        "event_continuation": {
            "close_after_window_duration_seconds": config.event_continuation_max_seconds,
            "boundary_evidence": "explicit_per_event_near_either_side",
        },
        "artifact": output.name,
    }
    write_json(manifest_path, base_manifest)
    log_build(
        "publish",
        day=config.scope_day,
        status="event_memory_ready",
        events=len(memory["events"]),
    )

    evidence_path, evidence_index = _publish_event_evidence_index(config, memory)
    final_manifest = {
        **base_manifest,
        "complete": True,
        "event_evidence_artifact": evidence_path.name,
        "event_evidence_statistics": evidence_index["statistics"],
    }
    write_json(manifest_path, final_manifest)
    log_build("publish", day=config.scope_day, status="complete")
    return EventBuildResult(
        output,
        len(config.ranges),
        chunk_count,
        len(memory["events"]),
        range_token_usage,
    )


def _publish_time(config: CollectionConfig, value: Any) -> str | float:
    return format_axis_time(
        parse_axis_time(value, config.time_axis), config.time_axis, config.timezone
    )


def _published_chunk_ranges(config: CollectionConfig) -> list[dict[str, str | float]]:
    return [
        {
            "start_time": _publish_time(config, start),
            "end_time": _publish_time(config, end),
        }
        for _, start, end in chunk_ranges(config)
    ]


def _validate_event_completeness(
    config: CollectionConfig, event_result: EventBuildResult, event_memory: dict[str, Any]
) -> None:
    """Reject incomplete Event coverage before publishing retrieval memory."""
    expected_chunks = _published_chunk_ranges(config)
    checks = {
        "event ranges": event_result.range_count == len(config.ranges),
        "event chunks": event_result.chunk_count == len(expected_chunks),
        "event coverage": _same_time_ranges(
            event_memory.get("scope", {}).get("covered_ranges"), expected_chunks
        ),
    }
    failed = [name for name, complete in checks.items() if not complete]
    if failed:
        raise RuntimeError("Event memory incomplete; refusing publication: " + ", ".join(failed))
    validate_event_memory(event_memory)


def _assemble_parallel_memory(
    config: CollectionConfig, event_result: EventBuildResult
) -> ParallelBuildResult:
    """Publish Event/Evidence Notes retrieval memory."""
    event_memory = read_json(event_result.path)
    _validate_event_completeness(config, event_result, event_memory)
    memory = normalize_memory_artifact(
        {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "scope_id": event_memory["scope_id"],
            "scope": event_memory["scope"],
            "wearer_identity": event_memory["wearer_identity"],
            "roster": event_memory["roster"],
            "events": event_memory["events"],
        }
    )
    evidence_index = read_json(config.output_dir / "event_evidence_index.json")
    validate_event_evidence_index(evidence_index, event_memory)
    memory = attach_evidence_note_memory(memory, evidence_index)
    memory_path = config.output_dir / "memory.json"
    write_json(memory_path, memory)
    return ParallelBuildResult(
        event_memory_path=event_result.path,
        memory_path=memory_path,
        event_count=event_result.event_count,
        event_token_usage=event_result.token_usage,
    )


def build_parallel_memories_global(
    configs: dict[str, CollectionConfig],
    *,
    max_workers: int,
) -> dict[str, ParallelBuildResult]:
    """Schedule multimodal Event work across days."""

    if not configs:
        return {}
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    scheduler_started = perf_counter()

    event_rows: dict[str, list[tuple[int, dict[str, Any], int, int]]] = {day: [] for day in configs}
    segment_counts: dict[str, int] = {}
    published: dict[str, ParallelBuildResult] = {}
    pending: deque[tuple[str, int, tuple[RangeSpec, ...]]] = deque()
    active: dict[Any, tuple[str, str]] = {}
    failures: list[tuple[str, str, Exception]] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for day, config in configs.items():
            config.validate()
            config.output_dir.mkdir(parents=True, exist_ok=True)
            prior_manifest = config.output_dir / "event_build_manifest.json"
            if prior_manifest.exists() and not config.force:
                old = read_json(prior_manifest)
                if (
                    isinstance(old, dict)
                    and old.get("event_builder_version") != EVENT_BUILDER_VERSION
                ):
                    raise ValueError(
                        f"Older Event day publication exists at {prior_manifest}; "
                        "choose a new output/work directory for the current memory format."
                    )
            cached = _load_cached_event_result(config)
            if cached is not None:
                log_build(
                    "scheduler",
                    day=day,
                    status="reuse",
                    elapsed=perf_counter() - scheduler_started,
                    source="event_day",
                )
                published[day] = _assemble_parallel_memory(config, cached)
            else:
                segments = _event_segments(config)
                segment_counts[day] = len(segments)
                pending.extend((day, index, specs) for index, specs in segments)
                log_build(
                    "scheduler",
                    day=day,
                    status="queued",
                    elapsed=perf_counter() - scheduler_started,
                    work="event",
                    segments=len(segments),
                )
        log_build(
            "scheduler",
            status="ready",
            elapsed=perf_counter() - scheduler_started,
            workers=max_workers,
            pending_events=len(pending),
        )

        while pending or active:
            while pending and len(active) < max_workers:
                day, index, specs = pending.popleft()
                future = pool.submit(_build_event_segment, configs[day], index, specs)
                active[future] = (day, f"{index:03d}")

            done, _ = wait(tuple(active), timeout=60, return_when=FIRST_COMPLETED)
            if not done:
                log_build(
                    "scheduler",
                    status="waiting",
                    elapsed=perf_counter() - scheduler_started,
                    active=len(active),
                    pending_events=len(pending),
                    tasks=",".join(f"{day}:{label}" for day, label in active.values()),
                )
                continue
            for future in done:
                day, range_label = active.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    failures.append((day, range_label, exc))
                    log_build(
                        "event",
                        day=day,
                        range_label=range_label,
                        status="failed",
                        elapsed=perf_counter() - scheduler_started,
                        error=exc,
                    )
                    continue
                event_rows[day].append(result)
                config = configs[day]
                if len(event_rows[day]) == segment_counts[day]:
                    events = _assemble_event_memory(
                        config,
                        event_rows[day],
                        max_workers=max_workers,
                    )
                    published[day] = _assemble_parallel_memory(config, events)

    if failures:
        day, range_label, exc = failures[0]
        raise RuntimeError(
            f"{len(failures)} memory build job(s) failed; first: {day} range={range_label}: {exc}"
        ) from exc

    if set(published) != set(configs):
        raise RuntimeError(
            "Event memory build did not publish: "
            + ", ".join(sorted(set(configs) - set(published)))
        )
    return published


__all__ = [
    "EventBuildResult",
    "ParallelBuildResult",
    "build_parallel_memories_global",
]
