"""Validation for the retrieval-facing memory contract (schema version 1.2).

The validator checks only canonical memory evidence_note and direct raw-pointer syntax.
Captions, model observations, confidence, and extracted images belong to build
checkpoints or manifests and are intentionally outside this interface.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from functools import cmp_to_key
from typing import Any

from evamm.common.utils import (
    MEMORY_TIME_AXES as TIME_AXES,
    compare_memory_axis_time as compare_axis_time,
    explicit_person_name,
    is_placeholder_fine_event,
    normalize_event_record,
    normalize_memory_artifact,
    parse_frame_locator,
    parse_memory_axis_time as parse_axis_time,
    parse_video_range_locator,
)

MEMORY_SCHEMA_VERSION = "1.2"
_ANONYMOUS_PERSON = re.compile(r"person_unknown_[0-9a-f]{12}")
_TOP_LEVEL_FIELDS = (
    "schema_version",
    "scope_id",
    "scope",
    "wearer_identity",
    "roster",
    "events",
)
_OPTIONAL_TOP_LEVEL_FIELDS = {"evidence_note", "sources"}
_EVIDENCE_NOTE_FIELDS = {
    "id",
    "event_id",
    "text",
    "source_ids",
    "source_status",
    "context_source_ids",
    "support_start_time",
    "support_end_time",
}
_SOURCE_FIELDS = {"id", "evidence_id", "modality", "start_time", "end_time", "raw_ptr", "text"}
_SCOPE_FIELDS = {"time_axis", "timezone", "day", "covered_ranges"}
_EVENT_FIELDS = {
    "id",
    "text",
    "summary",
    "evidence_note",
    "description",
    "start_time",
    "end_time",
    "available_at",
    "raw_ptr",
    "people",
    "keywords",
}
_EVENT_REQUIRED = (
    "id",
    "text",
    "start_time",
    "end_time",
    "available_at",
    "raw_ptr",
    "people",
)


class MemoryValidationError(ValueError):
    """Raised when a memory artifact violates one or more invariants."""

    def __init__(self, errors: Sequence[str] | str):
        normalized = (errors,) if isinstance(errors, str) else tuple(str(e) for e in errors)
        if not normalized:
            normalized = ("unknown validation error",)
        self.errors = normalized
        super().__init__(
            "memory artifact validation failed:\n" + "\n".join(f"- {error}" for error in normalized)
        )


class _Errors:
    def __init__(self, *, ignore_unknown_fields: bool = False) -> None:
        self.items: list[str] = []
        self.ignore_unknown_fields = ignore_unknown_fields

    def add(self, path: str, message: str) -> None:
        self.items.append(f"{path}: {message}")


def _is_sequence(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _required(item: Mapping[str, Any], fields: Sequence[str], errors: _Errors, path: str) -> None:
    for field in fields:
        if field not in item:
            errors.add(path, f"missing required field {field!r}")


def _unknown_fields(item: Mapping[str, Any], allowed: set[str], errors: _Errors, path: str) -> None:
    if errors.ignore_unknown_fields:
        return
    unknown = sorted(set(item) - allowed, key=repr)
    if unknown:
        errors.add(
            path, "contains unsupported fields " + ", ".join(repr(field) for field in unknown)
        )


def _ids(items: Any, errors: _Errors, path: str) -> dict[str, Mapping[str, Any]]:
    if not _is_sequence(items):
        errors.add(path, "must be an array")
        return {}
    result: dict[str, Mapping[str, Any]] = {}
    for index, item in enumerate(items):
        item_path = f"{path}[{index}]"
        if not isinstance(item, Mapping):
            errors.add(item_path, "must be an object")
            continue
        item_id = item.get("id")
        if not _string(item_id):
            errors.add(f"{item_path}.id", "must be a non-empty string")
            continue
        if item_id in result:
            errors.add(f"{item_path}.id", f"duplicate ID {item_id!r}")
        else:
            result[item_id] = item
    return result


def _parse_time(value: Any, axis: str, errors: _Errors, path: str) -> Any | None:
    try:
        return parse_axis_time(value, axis)
    except (TypeError, ValueError):
        if axis == "video_relative":
            errors.add(path, "must be a finite non-negative numeric second offset")
        elif axis == "day_relative":
            errors.add(path, "must be a timezone-aware DAYnT... timestamp")
        else:
            errors.add(path, "must use a supported relative time axis")
        return None


def _before(left: Any, right: Any, axis: str) -> bool:
    try:
        return compare_axis_time(left, right, axis) < 0
    except (TypeError, ValueError):
        return False


def _at_or_before(left: Any, right: Any, axis: str) -> bool:
    try:
        return compare_axis_time(left, right, axis) <= 0
    except (TypeError, ValueError):
        return False


def _validate_scope(
    memory: Mapping[str, Any], errors: _Errors
) -> tuple[str, Any | None, Any | None]:
    scope = memory.get("scope")
    if not isinstance(scope, Mapping):
        errors.add("scope", "must be an object")
        return "", None, None
    _unknown_fields(scope, _SCOPE_FIELDS, errors, "scope")
    axis = scope.get("time_axis")
    if axis not in TIME_AXES:
        errors.add("scope.time_axis", f"must be one of {sorted(TIME_AXES)}")
        return "", None, None
    if "timezone" in scope and not _string(scope.get("timezone")):
        errors.add("scope.timezone", "must be a non-empty timezone string")
    if axis == "day_relative":
        day = scope.get("day")
        if day is not None and not re.fullmatch(r"DAY[1-9]\d*", str(day), re.IGNORECASE):
            errors.add("scope.day", "must be DAYn on a day_relative axis")
    if axis == "video_relative" and "day" in scope and scope.get("day") is not None:
        errors.add("scope.day", "must be omitted on a video_relative axis")
    ranges = scope.get("covered_ranges")
    start = end = None
    if not _is_sequence(ranges) or not ranges:
        errors.add("scope.covered_ranges", "must be a non-empty array")
    else:
        previous_end = None
        for index, row in enumerate(ranges):
            path = f"scope.covered_ranges[{index}]"
            if not isinstance(row, Mapping):
                errors.add(path, "must be an object")
                continue
            row_start = _parse_time(row.get("start_time"), axis, errors, f"{path}.start_time")
            row_end = _parse_time(row.get("end_time"), axis, errors, f"{path}.end_time")
            if row_start is not None and row_end is not None:
                if not _before(row_start, row_end, axis):
                    errors.add(path, "start_time must be earlier than end_time")
                if previous_end is not None and not _at_or_before(previous_end, row_start, axis):
                    errors.add(path, "covered_ranges must be sorted and non-overlapping")
                previous_end = row_end
                if start is None:
                    start = row_start
                end = row_end
    return axis, start, end


def _validate_roster(memory: Mapping[str, Any], errors: _Errors) -> set[str]:
    roster = memory.get("roster")
    known: set[str] = set()
    if not _is_sequence(roster):
        errors.add("roster", "must be an array of person names")
    else:
        for index, person in enumerate(roster):
            path = f"roster[{index}]"
            if not _string(person):
                errors.add(path, "must be a non-empty string")
            elif person in known:
                errors.add(path, f"duplicate person name {person!r}")
            else:
                known.add(person)
    wearer = memory.get("wearer_identity")
    if wearer is None:
        # Standalone videos have no camera wearer or predefined cast.
        return known
    if not _string(wearer):
        errors.add("wearer_identity", "must be a non-empty string")
    elif wearer not in known:
        errors.add("wearer_identity", f"{wearer!r} is not present in roster")
    return known


def _validate_people(value: Any, known: set[str], errors: _Errors, path: str) -> set[str]:
    if not _is_sequence(value):
        errors.add(path, "must be an array of canonical person names")
        return set()
    people: set[str] = set()
    for index, person in enumerate(value):
        item_path = f"{path}[{index}]"
        if not _string(person):
            errors.add(item_path, "must be a non-empty string")
            continue
        if person in people:
            errors.add(item_path, f"duplicate person name {person!r}")
        people.add(person)
        if person not in known and _ANONYMOUS_PERSON.fullmatch(person) is None:
            errors.add(item_path, f"unknown person {person!r}")
    return people


def _validate_events(
    memory: Mapping[str, Any], errors: _Errors, axis: str, known: set[str]
) -> tuple[dict[str, Mapping[str, Any]], dict[str, tuple[Any, Any, Any]]]:
    raw_events = memory.get("events")
    events = _ids(raw_events, errors, "events")
    times: dict[str, tuple[Any, Any, Any]] = {}
    event_rows = raw_events if _is_sequence(raw_events) else []
    for index, event in enumerate(event_rows):
        path = f"events[{index}]"
        if not isinstance(event, Mapping):
            continue
        compact = "sources" not in memory and "evidence_note" in event
        required = (
            tuple(key for key in _EVENT_REQUIRED if key != "raw_ptr")
            if compact
            else _EVENT_REQUIRED
        )
        _required(event, required, errors, path)
        _unknown_fields(event, _EVENT_FIELDS, errors, path)
        event_id = event.get("id")
        if not _string(event_id):
            continue
        if not _string(event.get("text")):
            errors.add(f"{path}.text", "must be a non-empty string")
        elif is_placeholder_fine_event(event):
            errors.add(f"{path}.text", "synthetic placeholder Fine Event must not be published")
        if "summary" in event and not _string(event["summary"]):
            errors.add(f"{path}.summary", "must be a non-empty Fine Event summary")
        if "evidence_note" in event:
            notes = event["evidence_note"]
            if not _is_sequence(notes):
                errors.add(f"{path}.evidence_note", "must be an array of nested Evidence Notes")
            else:
                for offset, evidence_note in enumerate(notes):
                    evidence_note_path = f"{path}.evidence_note[{offset}]"
                    if not isinstance(evidence_note, Mapping):
                        errors.add(evidence_note_path, "Evidence note must be an object")
                        continue
                    required = (
                        ("id", "text", "source_status")
                        if compact
                        else ("text", "source_ids", "context_source_ids")
                    )
                    _required(evidence_note, required, errors, evidence_note_path)
                    _unknown_fields(
                        evidence_note,
                        {
                            "id",
                            "text",
                            "source_ids",
                            "source_status",
                            "context_source_ids",
                            "support_start_time",
                            "support_end_time",
                            "time_refs",
                        },
                        errors,
                        evidence_note_path,
                    )
                    if not _string(evidence_note.get("text")):
                        errors.add(f"{evidence_note_path}.text", "must be a non-empty claim")
                    if compact:
                        if not _string(evidence_note.get("id")):
                            errors.add(f"{evidence_note_path}.id", "must be a non-empty ID")
                        if evidence_note.get("source_status") not in ("recovered", "unrecovered"):
                            errors.add(
                                f"{evidence_note_path}.source_status", "invalid source status"
                            )
                    for key in () if compact else ("source_ids", "context_source_ids"):
                        refs = evidence_note.get(key)
                        if not _is_sequence(refs) or any(not _string(ref) for ref in refs):
                            errors.add(f"{evidence_note_path}.{key}", "must contain source IDs")
                        elif len(set(refs)) != len(refs):
                            errors.add(f"{evidence_note_path}.{key}", "source IDs must be unique")
        if "description" in event:
            if not _string(event["description"]):
                errors.add(f"{path}.description", "must be a non-empty Fine Event description")
        start = _parse_time(event.get("start_time"), axis, errors, f"{path}.start_time")
        end = _parse_time(event.get("end_time"), axis, errors, f"{path}.end_time")
        available = _parse_time(event.get("available_at"), axis, errors, f"{path}.available_at")
        times[event_id] = (start, end, available)
        if start is not None and end is not None and not _before(start, end, axis):
            errors.add(path, "start_time must be earlier than end_time")
        if end is not None and available is not None and not _at_or_before(end, available, axis):
            errors.add(f"{path}.available_at", "must be no earlier than end_time")
        if not compact or "raw_ptr" in event:
            try:
                _, raw_start_text, raw_end_text = parse_video_range_locator(event.get("raw_ptr"))
                raw_start = _parse_time(raw_start_text, axis, errors, f"{path}.raw_ptr.start")
                raw_end = _parse_time(raw_end_text, axis, errors, f"{path}.raw_ptr.end")
                if raw_start_text == raw_end_text:
                    errors.add(f"{path}.raw_ptr", "must identify a non-empty video range")
                elif (
                    raw_start is not None
                    and raw_end is not None
                    and not _before(raw_start, raw_end, axis)
                ):
                    errors.add(
                        f"{path}.raw_ptr", "start must be earlier than end on the memory time axis"
                    )
            except (TypeError, ValueError) as exc:
                errors.add(f"{path}.raw_ptr", str(exc))
        _validate_people(event.get("people"), known, errors, f"{path}.people")
        if "keywords" in event:
            keywords = event.get("keywords")
            if not _is_sequence(keywords):
                errors.add(f"{path}.keywords", "must be an array of strings")
            elif any(not _string(word) for word in keywords):
                errors.add(f"{path}.keywords", "must contain only non-empty strings")
            elif len(keywords) > 3:
                errors.add(f"{path}.keywords", "must contain at most three strings")

    return events, times


def _validate_evidence_note_memory(
    memory: Mapping[str, Any],
    errors: _Errors,
    axis: str,
    events: Mapping[str, Mapping[str, Any]],
) -> None:
    """Evidence notes and their source catalog are an optional, inseparable pair."""

    nested = any(
        isinstance(event, Mapping) and "evidence_note" in event for event in events.values()
    )
    if "evidence_note" not in memory and "sources" not in memory and not nested:
        return
    if "sources" not in memory and nested and "evidence_note" not in memory:
        ids = set()
        for event in events.values():
            notes = event.get("evidence_note", ())
            if not _is_sequence(notes):
                continue  # Already reported by _validate_events.
            for note in notes:
                if not isinstance(note, Mapping):
                    continue
                note_id = note.get("id")
                if not _string(note_id):
                    continue
                if note_id in ids:
                    errors.add("events", f"duplicate Evidence note ID {note_id!r}")
                ids.add(note_id)
                if any(key in note for key in ("source_ids", "context_source_ids")):
                    errors.add("events", "compact Evidence notes must omit source references")
                if ("support_start_time" in note) != ("support_end_time" in note):
                    errors.add("events", f"Evidence note {note_id} must include both support times")
                elif "support_start_time" in note:
                    start = _parse_time(
                        note["support_start_time"], axis, errors, f"{note_id}.support_start_time"
                    )
                    end = _parse_time(
                        note["support_end_time"], axis, errors, f"{note_id}.support_end_time"
                    )
                    if (
                        start is not None
                        and end is not None
                        and not _at_or_before(start, end, axis)
                    ):
                        errors.add(
                            note_id, "support_end_time must be no earlier than support_start_time"
                        )
        return
    if "sources" not in memory or ("evidence_note" not in memory and not nested):
        errors.add("memory", "published Evidence notes require a sources catalog")
        return
    raw_evidence_note = memory.get("evidence_note", [])
    sources = memory["sources"]
    if not isinstance(sources, Mapping):
        errors.add("sources", "must be an object keyed by source ID")
        return
    if nested:
        for event in events.values():
            for nested_index, evidence_note in enumerate(event.get("evidence_note", ())):
                if not isinstance(evidence_note, Mapping):
                    continue
                for field in ("source_ids", "context_source_ids"):
                    for ref in evidence_note.get(field, ()):
                        if ref not in sources:
                            errors.add(
                                f"events[{event['id']!r}].evidence_note[{nested_index}].{field}",
                                f"unknown source {ref!r}",
                            )
    for source_id, source in sources.items():
        path = f"sources[{source_id!r}]"
        if not _string(source_id) or not isinstance(source, Mapping):
            errors.add(path, "must be a source object keyed by non-empty ID")
            continue
        _unknown_fields(source, _SOURCE_FIELDS, errors, path)
        if source.get("id") != source_id:
            errors.add(path, "source id must match its catalog key")
        try:
            pointer = source.get("raw_ptr")
            try:
                parse_frame_locator(pointer)
            except (TypeError, ValueError):
                parse_video_range_locator(pointer)
        except (TypeError, ValueError):
            errors.add(f"{path}.raw_ptr", "must be a valid frame or video pointer")
        for field in ("start_time", "end_time"):
            if field in source:
                _parse_time(source[field], axis, errors, f"{path}.{field}")
    _ids(raw_evidence_note, errors, "evidence_note")
    if not _is_sequence(raw_evidence_note):
        return
    for index, evidence_note in enumerate(raw_evidence_note):
        path = f"evidence_note[{index}]"
        if not isinstance(evidence_note, Mapping):
            continue
        _required(
            evidence_note,
            ("id", "event_id", "text", "source_ids", "source_status", "context_source_ids"),
            errors,
            path,
        )
        _unknown_fields(evidence_note, _EVIDENCE_NOTE_FIELDS, errors, path)
        if not _string(evidence_note.get("text")):
            errors.add(f"{path}.text", "must be a non-empty claim")
        event_id = evidence_note.get("event_id")
        parent = events.get(event_id) if isinstance(event_id, str) else None
        if parent is None:
            errors.add(f"{path}.event_id", "must reference a published Fine Event")
        for field in ("source_ids", "context_source_ids"):
            refs = evidence_note.get(field)
            if not _is_sequence(refs) or any(not _string(ref) for ref in refs):
                errors.add(f"{path}.{field}", "must be an array of source IDs")
            else:
                if len(set(refs)) != len(refs):
                    errors.add(f"{path}.{field}", "must not repeat source IDs")
                missing = [ref for ref in refs if ref not in sources]
                if missing and evidence_note.get("source_status") == "recovered":
                    errors.add(f"{path}.{field}", f"unresolved source IDs: {missing[:3]}")
        if evidence_note.get("source_status") not in {"recovered", "unrecovered"}:
            errors.add(f"{path}.source_status", "must be recovered or unrecovered")
        if evidence_note.get("source_status") == "recovered" and not evidence_note.get(
            "source_ids"
        ):
            errors.add(f"{path}.source_status", "recovered Evidence note needs direct sources")
        has_start = "support_start_time" in evidence_note
        has_end = "support_end_time" in evidence_note
        if has_start != has_end:
            errors.add(path, "support start/end must appear together")
        elif has_start and axis:
            start = _parse_time(
                evidence_note["support_start_time"], axis, errors, f"{path}.support_start_time"
            )
            end = _parse_time(
                evidence_note["support_end_time"], axis, errors, f"{path}.support_end_time"
            )
            if start is not None and end is not None and not _before(start, end, axis):
                errors.add(path, "support start must precede support end")
            if parent is not None and start is not None and end is not None:
                parent_start = _parse_time(
                    parent.get("start_time"), axis, errors, f"{path}.parent_start"
                )
                parent_end = _parse_time(parent.get("end_time"), axis, errors, f"{path}.parent_end")
                if (
                    parent_start is not None
                    and parent_end is not None
                    and (
                        not _at_or_before(parent_start, start, axis)
                        or not _at_or_before(end, parent_end, axis)
                    )
                ):
                    errors.add(path, "Evidence note support must lie within its parent Event")


def validate_memory(memory: Mapping[str, Any], *, ignore_unknown_fields: bool = False) -> None:
    """Validate canonical Event/Evidence notes memory without external catalogs."""

    errors = _Errors(ignore_unknown_fields=ignore_unknown_fields)
    if not isinstance(memory, Mapping):
        raise MemoryValidationError("memory must be an object")
    missing = [field for field in _TOP_LEVEL_FIELDS if field not in memory]
    for field in missing:
        errors.add("memory", f"missing required top-level field {field!r}")
    unknown = sorted(
        set(memory) - set(_TOP_LEVEL_FIELDS) - _OPTIONAL_TOP_LEVEL_FIELDS,
        key=repr,
    )
    if unknown and not ignore_unknown_fields:
        errors.add(
            "memory",
            "contains unsupported top-level fields " + ", ".join(repr(field) for field in unknown),
        )
    if memory.get("schema_version") != MEMORY_SCHEMA_VERSION:
        errors.add("schema_version", f"must be {MEMORY_SCHEMA_VERSION!r}")
    validate_memory_content(memory, errors)


def validate_memory_content(memory: Mapping[str, Any], errors: _Errors | None = None) -> None:
    """Validate the scope, roster and evidence shared by both memory formats."""
    if errors is None:
        errors = _Errors(ignore_unknown_fields=False)
    if not _string(memory.get("scope_id")):
        errors.add("scope_id", "must be a non-empty string")
    axis, _, _ = _validate_scope(memory, errors)
    known_people = _validate_roster(memory, errors)
    if axis:
        events, _ = _validate_events(memory, errors, axis, known_people)
        _validate_evidence_note_memory(memory, errors, axis, events)
    if errors.items:
        raise MemoryValidationError(errors.items)


# Event memory construction, validation, and multi-day merging


EVENT_MEMORY_SCHEMA_VERSION = "2.0"
EVENT_MEMORY_TYPE = "event"

_EVENT_MEMORY_TOP_LEVEL_FIELDS = {
    "schema_version",
    "memory_type",
    "scope_id",
    "scope",
    "wearer_identity",
    "roster",
    "events",
}


def validate_event_memory(memory: Mapping[str, Any]) -> None:
    """Validate Event Memory records and exclude visual data from the top level."""

    if not isinstance(memory, Mapping):
        raise ValueError("event memory must be an object")
    missing = sorted(_EVENT_MEMORY_TOP_LEVEL_FIELDS - set(memory), key=repr)
    if missing:
        raise ValueError(
            "event memory is missing required top-level fields: "
            + ", ".join(repr(field) for field in missing)
        )
    unknown = sorted(set(memory) - _EVENT_MEMORY_TOP_LEVEL_FIELDS, key=repr)
    if unknown:
        raise ValueError(
            "event memory contains unsupported top-level fields: "
            + ", ".join(repr(field) for field in unknown)
        )
    if memory.get("schema_version") != EVENT_MEMORY_SCHEMA_VERSION:
        raise ValueError(f"event memory schema_version must be {EVENT_MEMORY_SCHEMA_VERSION!r}")
    if memory.get("memory_type") != EVENT_MEMORY_TYPE:
        raise ValueError("event memory memory_type must be 'event'")
    validate_memory_content(memory)


def _normalize_events(
    events: Iterable[Mapping[str, Any]], *, identity: str, axis: str
) -> list[Any]:
    """Normalize rows and remove duplicate publications of the same Event.

    A later finalized continuation can retain the complete prior Event text
    followed by a new paragraph. Keep the extended Event, never collapse
    different occurrences merely because their descriptions match.
    Conflicting rows with the same ID still fail strict validation.
    """

    normalized_events: list[Any] = []
    first_by_id: dict[str, Any] = {}
    first_by_occurrence: dict[tuple[Any, Any, str, str], dict[str, Any]] = {}
    for event in events:
        row = (
            normalize_event_record(dict(event), identity=identity)
            if isinstance(event, Mapping)
            else deepcopy(event)
        )
        if isinstance(row, dict):
            row.pop("keywords", None)
        event_id = row.get("id") if isinstance(row, Mapping) else None
        if isinstance(event_id, str):
            previous = first_by_id.get(event_id)
            if previous is not None and row == previous:
                continue
            first_by_id.setdefault(event_id, row)
        if isinstance(row, dict) and isinstance(row.get("text"), str):
            # Merge duplicate publications by occurrence, since distinct Events can share text.
            signature = (
                parse_axis_time(row["start_time"], axis),
                parse_axis_time(row["end_time"], axis),
                row["text"].strip(),
                str(row.get("description", "")).strip(),
            )
            previous = first_by_occurrence.get(signature)
            if previous is not None and previous["id"] != event_id:
                continue
            first_by_occurrence.setdefault(signature, row)
        normalized_events.append(row)

    # A later checkpoint can extend a closed Event under a new ID.
    by_start: dict[str, list[dict[str, Any]]] = {}
    for row in normalized_events:
        if isinstance(row, dict):
            by_start.setdefault(str(row.get("start_time")), []).append(row)
    superseded: set[str] = set()
    for siblings in by_start.values():
        if len(siblings) < 2:
            continue
        for short in siblings:
            text = str(short.get("text", "")).strip()
            if text and any(
                long["id"] != short["id"]
                and str(long.get("text", "")).startswith(text + "\n")
                and compare_axis_time(short["end_time"], long["end_time"], axis) < 0
                for long in siblings
            ):
                superseded.add(short["id"])
    return [
        row
        for row in normalized_events
        if not isinstance(row, dict) or row.get("id") not in superseded
    ]


def make_event_memory(
    *,
    scope_id: str,
    scope: Mapping[str, Any],
    wearer_identity: str | None,
    roster: Iterable[str],
    events: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Create and validate one immutable Event Memory payload."""

    normalized_events = _normalize_events(
        events, identity=wearer_identity, axis=str(scope["time_axis"])
    )
    # Preserve roster order when adding named participants.
    known_people = list(dict.fromkeys(roster))
    named_by_fold = {str(person).casefold(): str(person) for person in known_people}
    for event in normalized_events:
        if not isinstance(event, dict):
            continue
        people: list[str] = []
        for person in event.get("people", []):
            if not isinstance(person, str) or person.startswith("person_unknown_"):
                people.append(person)
                continue
            folded = person.casefold()
            if folded not in named_by_fold and explicit_person_name(person) is not None:
                named_by_fold[folded] = person
                known_people.append(person)
            people.append(named_by_fold.get(folded, person))
        event["people"] = list(dict.fromkeys(people))

    memory = {
        "schema_version": EVENT_MEMORY_SCHEMA_VERSION,
        "memory_type": EVENT_MEMORY_TYPE,
        "scope_id": scope_id,
        "scope": deepcopy(dict(scope)),
        "wearer_identity": wearer_identity,
        "roster": known_people,
        "events": normalized_events,
    }
    normalized = normalize_memory_artifact(memory)
    validate_event_memory(normalized)
    return normalized


def _compare_events(left: Mapping[str, Any], right: Mapping[str, Any], axis: str) -> int:
    for field in ("start_time", "end_time"):
        order = compare_axis_time(left[field], right[field], axis)
        if order:
            return order
    return (-1 if str(left["id"]) < str(right["id"]) else 1) if left["id"] != right["id"] else 0


def _compare_ranges(left: Mapping[str, Any], right: Mapping[str, Any], axis: str) -> int:
    order = compare_axis_time(left["start_time"], right["start_time"], axis)
    if order:
        return order
    return compare_axis_time(left["end_time"], right["end_time"], axis)


def merge_event_memories(
    memories: Iterable[Mapping[str, Any]],
    *,
    scope_id: str | None = None,
) -> dict[str, Any]:
    """Deterministically merge independent Range/Day Event Memories.

    Events are never regenerated or semantically re-written.  The operation
    only checks compatible metadata, rejects duplicate IDs/overlapping
    coverage, sorts records on the shared time axis, and emits a new immutable
    artifact.  A merge spanning multiple ``day_relative`` days omits the
    singular ``scope.day`` field, matching the combined-memory convention.
    """

    sources = [normalize_memory_artifact(memory) for memory in memories]
    if not sources:
        raise ValueError("at least one Event Memory is required for a merge")
    for memory in sources:
        validate_event_memory(memory)

    first = sources[0]
    first_scope = first["scope"]
    axis = first_scope["time_axis"]
    timezone = first_scope.get("timezone")
    wearer = first["wearer_identity"]
    roster = list(first["roster"])
    days: set[str] = set()
    all_have_day = True
    all_ranges: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for memory in sources:
        scope = memory["scope"]
        if scope["time_axis"] != axis or scope.get("timezone") != timezone:
            raise ValueError("Event Memories must use the same time axis and timezone")
        if memory["wearer_identity"] != wearer:
            raise ValueError("Event Memories must use the same wearer identity")
        roster = list(dict.fromkeys([*roster, *memory["roster"]]))
        day = scope.get("day")
        if day is not None:
            days.add(str(day))
        else:
            all_have_day = False
        all_ranges.extend(deepcopy(list(scope["covered_ranges"])))
        for event in memory["events"]:
            event_id = event["id"]
            if event_id in seen_ids:
                raise ValueError(f"duplicate Event ID while merging: {event_id}")
            seen_ids.add(event_id)
            all_events.append(deepcopy(event))

    all_ranges.sort(key=cmp_to_key(lambda left, right: _compare_ranges(left, right, axis)))
    previous_end: Any | None = None
    for row in all_ranges:
        if (
            previous_end is not None
            and compare_axis_time(previous_end, row["start_time"], axis) > 0
        ):
            raise ValueError("Event Memory coverage ranges must be non-overlapping")
        previous_end = row["end_time"]
    all_events.sort(key=cmp_to_key(lambda left, right: _compare_events(left, right, axis)))

    merged_scope: dict[str, Any] = {"time_axis": axis}
    if timezone is not None:
        merged_scope["timezone"] = timezone
    merged_scope["covered_ranges"] = all_ranges
    if axis == "day_relative" and all_have_day and len(days) == 1:
        merged_scope["day"] = next(iter(days))
    if scope_id is None:
        scope_id = str(first["scope_id"])
    return make_event_memory(
        scope_id=scope_id,
        scope=merged_scope,
        wearer_identity=wearer,
        roster=roster,
        events=all_events,
    )


__all__ = [
    "EVENT_MEMORY_SCHEMA_VERSION",
    "EVENT_MEMORY_TYPE",
    "make_event_memory",
    "merge_event_memories",
    "validate_event_memory",
]
