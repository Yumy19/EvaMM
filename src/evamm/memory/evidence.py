"""Small runtime contract for timestamped multimodal construction evidence.

The public memory artifact contains Events and nested Evidence notes.  These classes are construction-time values: they keep
the text/locator needed by the builder and, for a short-lived visual item,
the JPEG that is sent to the model.  Image bytes are never serialized into a
memory artifact or a checkpoint prompt.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evamm.common.utils import (
    content_hash,
    format_like,
    parse_memory_axis_time as parse_axis_time,
    parse_memory_timestamp as parse_timestamp,
    read_json,
    retrieval_note_id,
    shift_timestamp,
)

from .schema import validate_memory

DIRECT_MODALITIES = frozenset({"caption", "transcript", "frame", "ocr"})


@dataclass(frozen=True)
class EvidenceItem:
    """One directly observed, timestamped input item.

    ``image`` is deliberately runtime-only.  A frame still has a stable
    ``id`` and ``raw_ptr`` so a model can cite it in a build checkpoint while
    the actual image is passed through the multimodal request separately.
    ``derived_from_ids`` is reserved for derived hints and is never treated
    as an independent support item.
    """

    id: str
    start_time: str
    end_time: str
    modality: str | None = None
    raw_ptr: str | None = None
    text: str | None = None
    image: bytes | None = None
    sequence_id: str | None = None
    origin: str = "direct"
    derived_from_ids: tuple[str, ...] = ()
    kind: str | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("EvidenceItem.id must be non-empty")
        resolved_modality = self.modality or self.kind
        if resolved_modality not in DIRECT_MODALITIES:
            raise ValueError(f"unsupported EvidenceItem modality: {resolved_modality!r}")
        if self.modality and self.kind and self.modality != self.kind:
            raise ValueError("EvidenceItem modality and kind aliases disagree")
        object.__setattr__(self, "modality", resolved_modality)
        object.__setattr__(self, "kind", resolved_modality)
        start = parse_timestamp(self.start_time)
        end = parse_timestamp(self.end_time)
        if end <= start:
            raise ValueError("EvidenceItem.end_time must be after start_time")
        if self.modality in {"caption", "transcript", "ocr"} and not (self.text or "").strip():
            raise ValueError(f"{self.modality} EvidenceItem requires non-empty text")

    @property
    def is_derived(self) -> bool:
        return self.origin == "derived" or bool(self.derived_from_ids)

    def prompt_record(self, *, index: int) -> dict[str, Any]:
        """Return the JSON-safe metadata shown beside the model input image."""

        row: dict[str, Any] = {
            "index": index,
            "id": self.id,
            "modality": self.modality,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "raw_ptr": self.raw_ptr,
        }
        if self.text:
            row["text"] = self.text
        if self.sequence_id:
            row["sequence_id"] = self.sequence_id
        return row


@dataclass(frozen=True)
class EvidenceWindow:
    """A local processing window sent to one Fine Event Builder call."""

    scope_id: str
    start_time: str
    end_time: str
    evidence_items: tuple[EvidenceItem, ...]
    available_modalities: tuple[str, ...] = ()
    prior_frontier: tuple[Mapping[str, Any], ...] = ()
    is_final_window: bool = True
    derived_hints: tuple[Mapping[str, Any], ...] = ()
    boundary_context_ids: tuple[str, ...] = ()
    dialogue_context_items: tuple[EvidenceItem, ...] = ()
    current_start_time: str | None = None

    def __post_init__(self) -> None:
        start = parse_timestamp(self.start_time)
        end = parse_timestamp(self.end_time)
        if end <= start:
            raise ValueError("EvidenceWindow.end_time must be after start_time")
        if not self.evidence_items:
            raise ValueError("EvidenceWindow requires at least one evidence item")
        ids = [item.id for item in self.evidence_items]
        if len(ids) != len(set(ids)):
            raise ValueError("EvidenceWindow evidence item IDs must be unique")
        boundary_context_ids = tuple(dict.fromkeys(self.boundary_context_ids))
        unknown_boundary_ids = sorted(set(boundary_context_ids) - set(ids))
        if unknown_boundary_ids:
            raise ValueError(
                "EvidenceWindow boundary_context_ids must reference evidence items: "
                f"{unknown_boundary_ids[:3]}"
            )
        object.__setattr__(self, "boundary_context_ids", boundary_context_ids)
        dialogue = tuple(self.dialogue_context_items)
        if len({item.id for item in dialogue}) != len(dialogue):
            raise ValueError("dialogue context evidence IDs must be unique")
        if any(
            item.modality not in {"transcript", "caption"} or item.is_derived for item in dialogue
        ):
            raise ValueError("dialogue context must contain raw transcript/caption items only")
        actual_start = (
            parse_timestamp(self.current_start_time) if self.current_start_time else start
        )
        if actual_start < start or actual_start > end:
            raise ValueError("current_start_time must lie within the evidence window")
        if any(parse_timestamp(item.end_time) > actual_start for item in dialogue):
            raise ValueError("dialogue context must precede the current processing window")
        object.__setattr__(self, "dialogue_context_items", dialogue)
        derived_ids = [item.id for item in self.evidence_items if item.is_derived]
        if derived_ids:
            raise ValueError(
                "EvidenceWindow accepts direct EvidenceItems only; put derived "
                "material in derived_hints instead: "
                f"{derived_ids[:3]}"
            )
        modality_order = {"caption": 0, "transcript": 1, "ocr": 2, "frame": 3}
        ordered_items = tuple(
            sorted(
                self.evidence_items,
                key=lambda item: (
                    parse_timestamp(item.start_time),
                    parse_timestamp(item.end_time),
                    modality_order[item.modality],
                    item.id,
                ),
            )
        )
        object.__setattr__(self, "evidence_items", ordered_items)
        if any(
            parse_timestamp(item.end_time) <= start or parse_timestamp(item.start_time) >= end
            for item in self.evidence_items
        ):
            raise ValueError("EvidenceWindow items must intersect the window")
        if not self.available_modalities:
            object.__setattr__(
                self,
                "available_modalities",
                tuple(sorted({item.modality for item in self.evidence_items})),
            )
        else:
            if any(modality not in DIRECT_MODALITIES for modality in self.available_modalities):
                raise ValueError(
                    "EvidenceWindow.available_modalities contains an unsupported modality"
                )
            object.__setattr__(
                self,
                "available_modalities",
                tuple(
                    dict.fromkeys(
                        [*self.available_modalities, *(item.modality for item in ordered_items)]
                    )
                ),
            )

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "scope_id": self.scope_id,
            "window": {
                "start_time": self.start_time,
                "end_time": self.end_time,
                "is_final_window": self.is_final_window,
                "boundary_context_ids": list(self.boundary_context_ids),
            },
            "available_modalities": list(self.available_modalities),
            "prior_open_frontier": list(self.prior_frontier),
            "evidence_items": [
                item.prompt_record(index=index) for index, item in enumerate(self.evidence_items)
            ],
            # Hints alone cannot support an Evidence Note.
            "derived_hints": list(self.derived_hints),
        }


def frame_evidence_item(frame: Any, *, sequence_id: str | None = None) -> EvidenceItem:
    """Adapt a ``SampledFrame``-like value without importing video.py."""

    source_time = str(frame.source_time)
    return EvidenceItem(
        id=str(frame.frame_id),
        start_time=source_time,
        end_time=shift_timestamp(source_time, 0.000001),
        modality="frame",
        raw_ptr=str(frame.frame_id),
        image=frame.jpeg,
        sequence_id=sequence_id or getattr(frame, "sampling_span_id", None),
    )


def caption_evidence_items(captions: Iterable[Mapping[str, Any]]) -> list[EvidenceItem]:
    """Adapt dense captions and any attached transcript into direct items."""

    items: list[EvidenceItem] = []
    for caption in captions:
        caption_id = str(caption["id"])
        modality = (
            "transcript"
            if str(caption.get("source_kind", "caption")) == "transcript"
            else "caption"
        )
        items.append(
            EvidenceItem(
                id=caption_id,
                start_time=str(caption["start_time"]),
                end_time=str(caption["end_time"]),
                modality=modality,
                raw_ptr=caption.get("raw_ptr"),
                text=str(caption.get("text", "")),
            )
        )
        transcript = (
            "" if modality == "transcript" else str(caption.get("transcript", "") or "").strip()
        )
        if transcript:
            items.append(
                EvidenceItem(
                    id=f"{caption_id}:transcript",
                    start_time=str(caption["start_time"]),
                    end_time=str(caption["end_time"]),
                    modality="transcript",
                    raw_ptr=caption.get("raw_ptr"),
                    text=transcript,
                )
            )
    return items


def make_evidence_window(
    *,
    scope_id: str,
    start_time: str,
    end_time: str,
    captions: Iterable[Mapping[str, Any]] = (),
    frames: Iterable[Any] = (),
    prior_frontier: Iterable[Mapping[str, Any]] = (),
    is_final_window: bool = True,
    derived_hints: Iterable[Mapping[str, Any]] = (),
    boundary_context_ids: Iterable[str] = (),
    dialogue_context_items: Iterable[EvidenceItem] = (),
) -> EvidenceWindow:
    """Create one canonical evidence window from whichever sources exist."""

    items = [*caption_evidence_items(captions)]
    items.extend(
        frame_evidence_item(
            frame,
            sequence_id=getattr(frame, "sampling_span_id", None),
        )
        for frame in frames
    )
    window_start = parse_timestamp(start_time)
    window_end = parse_timestamp(end_time)
    clipped: list[EvidenceItem] = []
    for item in items:
        item_start = max(window_start, parse_timestamp(item.start_time))
        item_end = min(window_end, parse_timestamp(item.end_time))
        if item_end <= item_start:
            continue
        if item_start != parse_timestamp(item.start_time) or item_end != parse_timestamp(
            item.end_time
        ):
            item = replace(
                item,
                start_time=format_like(item_start, item.start_time),
                end_time=format_like(item_end, item.end_time),
            )
        clipped.append(item)
    items = clipped
    # Break timestamp ties deterministically to keep prompt indices stable.
    modality_order = {"caption": 0, "transcript": 1, "ocr": 2, "frame": 3}
    items.sort(
        key=lambda item: (
            parse_timestamp(item.start_time),
            parse_timestamp(item.end_time),
            modality_order[item.modality],
            item.id,
        )
    )
    return EvidenceWindow(
        scope_id=scope_id,
        start_time=start_time,
        end_time=end_time,
        evidence_items=tuple(items),
        prior_frontier=tuple(prior_frontier),
        is_final_window=is_final_window,
        derived_hints=tuple(derived_hints),
        boundary_context_ids=tuple(boundary_context_ids),
        dialogue_context_items=tuple(dialogue_context_items),
    )


# Event-to-evidence index


EVENT_EVIDENCE_INDEX_SCHEMA_VERSION = "1.4"


def _stage_data(path: Path) -> Mapping[str, Any] | None:
    try:
        record = read_json(path)
    except (OSError, TypeError, ValueError):
        return None
    if not isinstance(record, Mapping):
        return None
    data = record.get("data", record)
    return data if isinstance(data, Mapping) else None


def _published_evidence_time(value: Any, axis: str) -> str:
    """Validate and retain the dataset-native timestamp."""

    if axis == "video_relative":
        return str(parse_axis_time(value, axis))
    if axis != "day_relative":
        raise ValueError(f"unknown Event evidence time axis: {axis!r}")
    parse_axis_time(value, axis)
    return str(value)


def _deduplicate_evidence_note_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse re-exported evidence_note only when their direct sources overlap."""

    merged: list[dict[str, Any]] = []
    for incoming in rows:
        text = str(incoming.get("text", "")).strip()
        if not text:
            continue
        refs = list(dict.fromkeys(str(ref) for ref in incoming["evidence_ids"]))
        context_ids = list(
            dict.fromkeys(str(ref) for ref in incoming.get("context_evidence_ids", []))
        )
        key = " ".join(text.split()).rstrip(" .").casefold()
        matches = (
            [
                previous
                for previous in merged
                if " ".join(previous["text"].split()).rstrip(" .").casefold() == key
                and set(refs).intersection(previous["evidence_ids"])
            ]
            if refs
            else []
        )
        if not matches:
            merged.append({"text": text, "evidence_ids": refs, "context_evidence_ids": context_ids})
            continue
        target = matches[0]
        for row in matches[1:]:
            target["evidence_ids"].extend(
                ref for ref in row["evidence_ids"] if ref not in target["evidence_ids"]
            )
            target["context_evidence_ids"].extend(
                ref
                for ref in row["context_evidence_ids"]
                if ref not in target["context_evidence_ids"]
            )
            merged.remove(row)
        target["evidence_ids"].extend(ref for ref in refs if ref not in target["evidence_ids"])
        target["context_evidence_ids"].extend(
            ref for ref in context_ids if ref not in target["context_evidence_ids"]
        )
    return merged


def build_event_evidence_index(
    event_memory: Mapping[str, Any],
    stage_paths: Sequence[Path],
) -> dict[str, Any]:
    """Derive direct evidence for finalized Events from build checkpoints."""

    scope = event_memory.get("scope", {})
    axis = str(scope.get("time_axis", "day_relative"))
    evidence_by_id: dict[str, dict[str, Any]] = {}
    evidence_ids_by_event: dict[str, list[str]] = {}
    evidence_note_rows_by_event: dict[str, list[dict[str, Any]]] = {}
    context_ids_by_event: dict[str, list[str]] = {}

    # Merge source links across duplicate publications of the same Event.
    canonical_by_occurrence = {
        (
            event["text"].strip(),
            str(event.get("description", "")).strip(),
            parse_axis_time(event["start_time"], axis),
            parse_axis_time(event["end_time"], axis),
        ): event["id"]
        for event in event_memory.get("events", [])
        if isinstance(event, Mapping)
        and all(field in event for field in ("text", "start_time", "end_time", "id"))
    }

    published_by_start: dict[Any, list[Mapping[str, Any]]] = {}
    for event in event_memory.get("events", []):
        if isinstance(event, Mapping):
            published_by_start.setdefault(parse_axis_time(event["start_time"], axis), []).append(
                event
            )

    for path in stage_paths:
        data = _stage_data(path)
        if data is None:
            continue
        debug = data.get("debug")
        if not isinstance(debug, Mapping) or not isinstance(
            debug.get("published_event_evidence_note"), Mapping
        ):
            raise ValueError(f"Stage lacks current Note publication data: {path}")
        event_alias: dict[str, str] = {}
        # Same-onset fallback is safe only when the stage itself contains
        # a unique Fine Event starting at that time.
        stage_start_counts: dict[Any, int] = {}
        for stage_event in data.get("events", []):
            if not isinstance(stage_event, Mapping):
                continue
            try:
                onset = parse_axis_time(
                    _published_evidence_time(stage_event["start_time"], axis),
                    axis,
                )
            except (KeyError, TypeError, ValueError):
                continue
            stage_start_counts[onset] = stage_start_counts.get(onset, 0) + 1
        for row in data.get("events", []):
            if not isinstance(row, Mapping):
                continue
            try:
                signature = (
                    str(row["text"]).strip(),
                    str(row.get("description", "")).strip(),
                    parse_axis_time(_published_evidence_time(row["start_time"], axis), axis),
                    parse_axis_time(_published_evidence_time(row["end_time"], axis), axis),
                )
            except (KeyError, TypeError, ValueError):
                continue
            canonical = canonical_by_occurrence.get(signature)
            if canonical is None:
                # A later continuation can supersede a shorter Event under another ID.
                candidates = [
                    event
                    for event in published_by_start.get(signature[2], [])
                    if parse_axis_time(event["end_time"], axis) > signature[3]
                    and (
                        not row.get("people")
                        or not event.get("people")
                        or set(row["people"]).intersection(event["people"])
                    )
                ]
                if len(candidates) == 1 and stage_start_counts.get(signature[2]) == 1:
                    canonical = candidates[0]["id"]
            if canonical is not None:
                event_alias[str(row["id"])] = canonical

        # Use original annotation times before clipping at window boundaries.
        original_items = [
            *data.get("captions", []),
            *data.get("transcripts", []),
        ]
        for item in [
            *original_items,
            *debug.get("dialogue_context_items", []),
            *debug.get("evidence_items", []),
        ]:
            if not isinstance(item, Mapping):
                continue
            evidence_id = item.get("id")
            raw_ptr = item.get("raw_ptr")
            if not isinstance(evidence_id, str) or not evidence_id:
                continue
            if not isinstance(raw_ptr, str) or not raw_ptr:
                continue
            modality = item.get("modality") or item.get("source_kind", "caption")
            evidence_by_id.setdefault(
                evidence_id,
                {
                    "evidence_id": evidence_id,
                    "modality": modality,
                    "start_time": item.get("start_time"),
                    "end_time": item.get("end_time"),
                    "raw_ptr": raw_ptr,
                    **({"text": item["text"]} if item.get("text") else {}),
                },
            )
        event_evidence = debug.get("published_event_evidence", {})
        if isinstance(event_evidence, Mapping):
            for event_id, refs in event_evidence.items():
                if not isinstance(refs, Mapping):
                    continue
                canonical_id = event_alias.get(str(event_id), str(event_id))
                collected = evidence_ids_by_event.setdefault(canonical_id, [])
                for item_id in refs.get("direct_evidence_ids", []):
                    if isinstance(item_id, str) and item_id not in collected:
                        collected.append(item_id)
                context = context_ids_by_event.setdefault(canonical_id, [])
                for item_id in refs.get("context_evidence_ids", []):
                    if isinstance(item_id, str) and item_id not in context:
                        context.append(item_id)

        published = debug.get("published_event_evidence_note", {})
        if not isinstance(published, Mapping):
            continue
        for event_id, notes in published.items():
            if not isinstance(event_id, str) or not isinstance(notes, list):
                continue
            canonical_id = event_alias.get(event_id, event_id)
            collected = evidence_ids_by_event.setdefault(canonical_id, [])
            evidence_note_rows = evidence_note_rows_by_event.setdefault(canonical_id, [])
            for evidence_note in notes:
                if not isinstance(evidence_note, Mapping):
                    continue
                refs = (
                    evidence_note.get("supporting_evidence_ids")
                    or evidence_note.get("evidence_item_ids")
                    or []
                )
                if not isinstance(refs, list):
                    continue
                evidence_ids = list(dict.fromkeys(str(ref) for ref in refs))
                if str(evidence_note.get("text", "")).strip():
                    evidence_note_rows.append(
                        {
                            "text": str(evidence_note["text"]).strip(),
                            "evidence_ids": evidence_ids,
                            "context_evidence_ids": list(
                                dict.fromkeys(
                                    str(ref)
                                    for ref in evidence_note.get("context_evidence_ids", [])
                                )
                            ),
                        }
                    )
                for evidence_id in evidence_ids:
                    if evidence_id not in collected:
                        collected.append(evidence_id)

    postings: dict[str, list[dict[str, Any]]] = {}
    evidence_note_postings: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    evidence_note_count = 0
    grounded_evidence_note_count = 0
    event_context: dict[str, list[str]] = {}
    missing_source_ids: set[str] = set()
    for event in event_memory.get("events", []):
        if not isinstance(event, Mapping):
            continue
        event_id = str(event.get("id", ""))
        rows = [
            {
                **evidence_by_id[evidence_id],
                **{
                    field: _published_evidence_time(evidence_by_id[evidence_id][field], axis)
                    for field in ("start_time", "end_time")
                    if evidence_by_id[evidence_id].get(field) is not None
                },
            }
            for evidence_id in evidence_ids_by_event.get(event_id, [])
            if evidence_id in evidence_by_id
        ]
        postings[event_id] = rows
        missing_source_ids.update(
            ref for ref in evidence_ids_by_event.get(event_id, []) if ref not in evidence_by_id
        )
        event_context[event_id] = list(context_ids_by_event.get(event_id, []))
        missing_source_ids.update(
            ref for ref in event_context[event_id] if ref not in evidence_by_id
        )
        if not rows:
            missing.append(event_id)

        notes = _deduplicate_evidence_note_rows(evidence_note_rows_by_event.get(event_id, []))
        event_support = {row["evidence_id"]: row for row in rows}
        for evidence_note in notes:
            requested_ids = evidence_note["evidence_ids"]
            evidence_note["evidence_ids"] = [ref for ref in requested_ids if ref in event_support]
            missing_ids = [ref for ref in requested_ids if ref not in event_support]
            missing_source_ids.update(missing_ids)
            missing_source_ids.update(
                ref for ref in evidence_note["context_evidence_ids"] if ref not in evidence_by_id
            )
            if missing_ids:
                evidence_note["missing_evidence_ids"] = missing_ids
            support = [event_support[ref] for ref in evidence_note["evidence_ids"]]
            valid_times = [
                row
                for row in support
                if isinstance(row.get("start_time"), str) and isinstance(row.get("end_time"), str)
            ]
            # Clip note support to the Event without changing source timestamps.
            clipped = []
            for source in valid_times:
                start = (
                    max(
                        (source["start_time"], event["start_time"]),
                        key=lambda value: parse_axis_time(value, axis),
                    )
                    if event.get("start_time") is not None
                    else source["start_time"]
                )
                end = (
                    min(
                        (source["end_time"], event["end_time"]),
                        key=lambda value: parse_axis_time(value, axis),
                    )
                    if event.get("end_time") is not None
                    else source["end_time"]
                )
                if parse_axis_time(start, axis) < parse_axis_time(end, axis):
                    clipped.append((start, end))
            if clipped:
                evidence_note["support_start_time"] = min(
                    (start for start, _ in clipped),
                    key=lambda value: parse_axis_time(value, axis),
                )
                evidence_note["support_end_time"] = max(
                    (end for _, end in clipped),
                    key=lambda value: parse_axis_time(value, axis),
                )
            evidence_note_count += 1
            if (
                support
                and not missing_ids
                and all(ref in evidence_by_id for ref in evidence_note["context_evidence_ids"])
            ):
                grounded_evidence_note_count += 1
        evidence_note_postings[event_id] = notes

    used_source_ids = (
        {row["evidence_id"] for rows in postings.values() for row in rows}
        | {ref for refs in event_context.values() for ref in refs}
        | {
            ref
            for rows in evidence_note_postings.values()
            for evidence_note in rows
            for ref in evidence_note.get("context_evidence_ids", [])
        }
    )
    sources = {
        evidence_id: {
            "id": evidence_id,
            **{
                key: (
                    _published_evidence_time(value, axis)
                    if key in {"start_time", "end_time"} and value is not None
                    else value
                )
                for key, value in evidence_by_id[evidence_id].items()
                if value is not None
            },
        }
        for evidence_id in sorted(used_source_ids)
        if evidence_id in evidence_by_id
    }
    published_event_ids = set(postings)
    orphan_evidence_note_event_ids = sorted(
        event_id
        for event_id, evidence_note in evidence_note_rows_by_event.items()
        if evidence_note and event_id not in published_event_ids
    )
    return {
        "schema_version": EVENT_EVIDENCE_INDEX_SCHEMA_VERSION,
        "scope_id": event_memory.get("scope_id"),
        "event_memory_fingerprint": content_hash(event_memory),
        "events": postings,
        "event_context": event_context,
        "evidence_note": evidence_note_postings,
        "sources": sources,
        "statistics": {
            "evidence_note_count": evidence_note_count,
            "grounded_evidence_note_count": grounded_evidence_note_count,
            "missing_evidence_note_count": evidence_note_count - grounded_evidence_note_count,
            "fine_event_count": len(postings),
            "grounded_event_count": sum(bool(rows) for rows in postings.values()),
            "missing_event_count": len(missing),
            "missing_event_ids": missing,
            "missing_source_ids": sorted(missing_source_ids),
            "orphan_evidence_note_event_count": len(orphan_evidence_note_event_ids),
            "orphan_evidence_note_event_ids": orphan_evidence_note_event_ids,
        },
    }


def merge_event_evidence_indexes(
    event_memory: Mapping[str, Any],
    daily_indexes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Merge completed daily source postings without remapping Event IDs."""

    events: dict[str, list[dict[str, Any]]] = {}
    evidence_note: dict[str, list[dict[str, Any]]] = {}
    contexts: dict[str, list[str]] = {}
    sources: dict[str, dict[str, Any]] = {}
    missing_source_ids: set[str] = set()
    orphan_evidence_note_event_ids: set[str] = set()
    for daily in daily_indexes:
        if daily.get("schema_version") != EVENT_EVIDENCE_INDEX_SCHEMA_VERSION:
            raise ValueError("all-days evidence requires current-version daily indexes")
        for event_id, rows in daily["events"].items():
            if event_id in events:
                raise ValueError(f"duplicate Event ID in all-days evidence: {event_id}")
            events[event_id] = list(rows)
            evidence_note[event_id] = list(daily["evidence_note"][event_id])
            contexts[event_id] = list(daily["event_context"][event_id])
        missing_source_ids.update(daily.get("statistics", {}).get("missing_source_ids", []))
        orphan_evidence_note_event_ids.update(
            daily.get("statistics", {}).get("orphan_evidence_note_event_ids", [])
        )
        for source_id, row in daily["sources"].items():
            if source_id in sources and sources[source_id] != row:
                raise ValueError(f"conflicting source ID in all-days evidence: {source_id}")
            sources[source_id] = dict(row)

    all_event_ids = {
        str(event["id"]) for event in event_memory.get("events", []) if isinstance(event, Mapping)
    }
    if set(events) != all_event_ids:
        raise ValueError("all-days Event evidence does not cover exactly the published Fine Events")
    missing_events = [event_id for event_id, rows in events.items() if not rows]
    total_evidence_note = sum(len(rows) for rows in evidence_note.values())
    grounded_evidence_note = sum(
        bool(evidence_note.get("evidence_ids"))
        and all(
            ref in sources
            for ref in [
                *evidence_note["evidence_ids"],
                *evidence_note.get("context_evidence_ids", []),
            ]
        )
        for rows in evidence_note.values()
        for evidence_note in rows
    )
    merged = {
        "schema_version": EVENT_EVIDENCE_INDEX_SCHEMA_VERSION,
        "scope_id": event_memory.get("scope_id"),
        "event_memory_fingerprint": content_hash(event_memory),
        "events": events,
        "event_context": contexts,
        "evidence_note": evidence_note,
        "sources": sources,
        "statistics": {
            "evidence_note_count": total_evidence_note,
            "grounded_evidence_note_count": grounded_evidence_note,
            "missing_evidence_note_count": total_evidence_note - grounded_evidence_note,
            "fine_event_count": len(events),
            "grounded_event_count": len(events) - len(missing_events),
            "missing_event_count": len(missing_events),
            "missing_event_ids": missing_events,
            "missing_source_ids": sorted(missing_source_ids),
            "orphan_evidence_note_event_count": len(orphan_evidence_note_event_ids),
            "orphan_evidence_note_event_ids": sorted(orphan_evidence_note_event_ids),
        },
    }
    validate_event_evidence_index(merged, event_memory)
    return merged


def validate_event_evidence_index(
    index: Mapping[str, Any],
    event_memory: Mapping[str, Any],
) -> None:
    if index.get("schema_version") != EVENT_EVIDENCE_INDEX_SCHEMA_VERSION:
        raise ValueError("unsupported EventEvidenceIndex schema version")
    if index.get("scope_id") != event_memory.get("scope_id"):
        raise ValueError("EventEvidenceIndex scope does not match Event Memory")
    postings = index.get("events")
    if not isinstance(postings, Mapping):
        raise ValueError("EventEvidenceIndex events must be an object")

    expected_ids = {
        str(event["id"]) for event in event_memory.get("events", []) if isinstance(event, Mapping)
    }
    if set(postings) != expected_ids:
        raise ValueError("EventEvidenceIndex must contain exactly the Fine Events")
    notes_by_event = index.get("evidence_note")
    if not isinstance(notes_by_event, Mapping) or set(notes_by_event) != expected_ids:
        raise ValueError("EventEvidenceIndex evidence_note must cover exactly the Fine Events")
    sources = index.get("sources")
    contexts = index.get("event_context")
    if not isinstance(sources, Mapping):
        raise ValueError("EventEvidenceIndex sources must be an object")
    if not isinstance(contexts, Mapping) or set(contexts) != expected_ids:
        raise ValueError("EventEvidenceIndex event_context must cover exactly the Fine Events")
    for source_id, source in sources.items():
        if not isinstance(source, Mapping) or source.get("id") != source_id:
            raise ValueError("EventEvidenceIndex source IDs must agree with their keys")
        if not isinstance(source.get("raw_ptr"), str) or not source["raw_ptr"]:
            raise ValueError("EventEvidenceIndex source raw_ptr must be non-empty")
    known_missing = set(index.get("statistics", {}).get("missing_source_ids", []))
    fine_by_id = {
        str(event["id"]): event
        for event in event_memory.get("events", [])
        if isinstance(event, Mapping)
    }
    for event_id, rows in postings.items():
        if not isinstance(rows, list):
            raise ValueError(f"EventEvidenceIndex posting for {event_id!r} must be an array")
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("EventEvidenceIndex evidence rows must be objects")
            if not isinstance(row.get("evidence_id"), str) or not row["evidence_id"]:
                raise ValueError("EventEvidenceIndex evidence_id must be non-empty")
            if not isinstance(row.get("raw_ptr"), str) or not row["raw_ptr"]:
                raise ValueError("EventEvidenceIndex raw_ptr must be non-empty")
            axis = str(event_memory.get("scope", {}).get("time_axis", "day_relative"))
            for field in ("start_time", "end_time"):
                if row.get(field) is not None:
                    parse_axis_time(row[field], axis)
        axis = str(event_memory.get("scope", {}).get("time_axis", "day_relative"))
        support_ids = {row["evidence_id"] for row in rows}
        if support_ids - set(sources):
            raise ValueError("EventEvidenceIndex Event direct sources are unresolved")
        if not isinstance(contexts[event_id], list) or any(
            ref not in sources and ref not in known_missing for ref in contexts[event_id]
        ):
            raise ValueError("EventEvidenceIndex has unreported missing Event context")
        if not isinstance(notes_by_event[event_id], list):
            raise ValueError("EventEvidenceIndex evidence_note for each Event must be an array")
        for evidence_note in notes_by_event[event_id]:
            if (
                not isinstance(evidence_note, Mapping)
                or not isinstance(evidence_note.get("text"), str)
                or not evidence_note["text"].strip()
            ):
                raise ValueError("EventEvidenceIndex Evidence note must have non-empty text")
            refs = evidence_note.get("evidence_ids")
            if not isinstance(refs, list) or any(
                not isinstance(ref, str) or ref not in support_ids for ref in refs
            ):
                raise ValueError(
                    "EventEvidenceIndex Evidence note support must belong to its Event"
                )
            if not isinstance(evidence_note.get("context_evidence_ids"), list) or any(
                ref not in sources and ref not in known_missing
                for ref in evidence_note["context_evidence_ids"]
            ):
                raise ValueError("EventEvidenceIndex has unreported missing Evidence note context")
            for field in ("support_start_time", "support_end_time"):
                if field in evidence_note:
                    parse_axis_time(evidence_note[field], axis)
            if "support_start_time" in evidence_note and "support_end_time" in evidence_note:
                if parse_axis_time(evidence_note["support_start_time"], axis) >= parse_axis_time(
                    evidence_note["support_end_time"], axis
                ):
                    raise ValueError(
                        "EventEvidenceIndex Evidence note support span must be increasing"
                    )
                parent = fine_by_id[event_id]
                if all(field in parent for field in ("start_time", "end_time")) and (
                    parse_axis_time(evidence_note["support_start_time"], axis)
                    < parse_axis_time(parent["start_time"], axis)
                    or parse_axis_time(evidence_note["support_end_time"], axis)
                    > parse_axis_time(parent["end_time"], axis)
                ):
                    raise ValueError("EventEvidenceIndex Evidence note support exceeds its Event")


__all__ = [
    "EVENT_EVIDENCE_INDEX_SCHEMA_VERSION",
    "build_event_evidence_index",
    "merge_event_evidence_indexes",
    "validate_event_evidence_index",
]


# Evidence Note attachment and retrieval compaction


def _event_notes(event_id: str, rows, sources: Mapping[str, Any]) -> list[dict[str, Any]]:
    notes = []
    seen = set()
    for row in rows:
        text = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()
        if not text:
            continue
        refs = list(dict.fromkeys(map(str, row.get("evidence_ids", ()))))
        # Deduplication ignores reference order. Published IDs preserve it.
        key = (text, frozenset(refs))
        if key in seen:
            continue
        seen.add(key)
        direct = [ref for ref in refs if ref in sources]
        note = {"text": text, "source_status": "recovered" if direct else "unrecovered"}
        for field in ("support_start_time", "support_end_time"):
            if row.get(field) is not None:
                note[field] = row[field]
        note["id"] = retrieval_note_id(event_id, len(notes), text, direct)
        notes.append(note)
    return notes


def attach_evidence_note_memory(
    memory: Mapping[str, Any],
    evidence_index: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach Notes to their Events and leave raw references in the evidence index."""
    postings = evidence_index.get("evidence_note", {})
    sources = evidence_index.get("sources", {})
    if not isinstance(postings, Mapping) or not isinstance(sources, Mapping):
        raise ValueError("Expected Evidence Notes grouped by Event and a source catalog")
    events = []
    for event in memory["events"]:
        event_id = str(event["id"])
        row = {k: v for k, v in event.items() if k not in ("keywords", "raw_ptr")}
        row["summary"] = row["text"]
        row["evidence_note"] = _event_notes(event_id, postings.get(event_id, ()), sources)
        events.append(row)
    result = {k: v for k, v in memory.items() if k not in ("sources", "evidence_note")}
    result["events"] = events
    validate_memory(result)
    return result
