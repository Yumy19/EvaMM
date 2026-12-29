"""Event times, Evidence Note semantics, recent context and ledger projection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import Any

from evamm.common.utils import parse_timestamp, seconds_between

# Event temporal helpers


def event_intervals(event, parse_time):
    """Return physical + mentioned intervals, preserving their separate routes."""
    # Synthetic occurrence anchors can carry multiple disjoint member spans
    # without incorrectly treating their enclosing envelope as one occurrence.
    if event.get("_time_intervals") is not None:
        return tuple(dict.fromkeys(event["_time_intervals"]))
    spans = [(parse_time(event["start_time"]), parse_time(event["end_time"]))]
    for ref in event.get("ref_time", ()):
        spans.append((parse_time(ref["start_time"]), parse_time(ref["end_time"])))
    return tuple(dict.fromkeys(spans))


def event_positions(event, parse_time):
    """Unique chronological entries, omitting a ref overlapping the source start."""
    spans = event_intervals(event, parse_time)
    source_start = spans[0][0]
    seen = {source_start}
    positions = [source_start]
    for start, end in spans[1:]:
        if start <= source_start < end or start in seen:
            continue
        seen.add(start)
        positions.append(start)
    return tuple(sorted(positions))


def event_order_key(event, parse_time, *, latest=False):
    positions = event_positions(event, parse_time)
    return max(positions) if latest else min(positions)


def interval_matches(event, time_range, parse_time):
    if time_range is None:
        return True
    start, end = time_range
    return any(left < end and right > start for left, right in event_intervals(event, parse_time))


# Evidence semantics


def event_semantics(event: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return the Event summary and structured Evidence Notes."""
    summary = event.get("summary")
    summary_text = summary.strip() if isinstance(summary, str) else ""
    evidence_note = event.get("evidence_note")
    normalized: list[dict[str, Any]] = []
    if isinstance(evidence_note, Sequence) and not isinstance(evidence_note, (str, bytes)):
        for row in evidence_note:
            if isinstance(row, Mapping):
                value = str(row.get("text", "")).strip()
                if value:
                    normalized.append({**row, "text": value})
    return summary_text, normalized


def person_search_text(event: Mapping[str, Any]) -> str:
    """Collect searchable mentions from an Event and its Evidence Notes."""
    summary, notes = event_semantics(event)
    parts = [str(event.get("text") or ""), summary]
    parts.extend(map(str, event.get("keywords", ())))
    parts.extend(note["text"] for note in notes)
    return " ".join(parts).casefold()


def evidence_note_time_fields(
    row: Mapping[str, Any],
    *,
    fallback_start: Any = None,
    fallback_end: Any = None,
) -> dict[str, Any]:
    """Label an Evidence Note timestamp by what the time locates."""

    start = row.get("support_start_time")
    if start is None:
        start = row.get("start_time")
    if start is None:
        start = fallback_start
    end = row.get("support_end_time")
    if end is None:
        end = row.get("end_time")
    if end is None:
        end = fallback_end
    form = str(row.get("evidence_form") or "").strip().casefold()
    role = (
        "statement_time"
        if form == "statement"
        else "observed_event_time"
        if form == "observation"
        else "evidence_time"
    )
    result: dict[str, Any] = {"evidence_time_role": role}
    if start is not None:
        result["evidence_start_time"] = start
    if end is not None:
        result["evidence_end_time"] = end
    return result


# Evidence formatting


def time_sort_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value))
    if isinstance(value, str):
        try:
            return (0, float(value))
        except ValueError:
            try:
                parsed = parse_timestamp(value)
                return (0, float(parsed) if isinstance(parsed, float) else parsed.timestamp())
            except (TypeError, ValueError, OverflowError):
                pass
    return (1, str(value))


# Frame Evidence Note context


def frame_evidence_note_context(executor, capture):
    if not hasattr(executor, "_frame_evidence_note_spans"):
        spans = []
        for evidence_note in executor.evidence_note_by_id.values():
            fields = evidence_note_time_fields(evidence_note)
            start, end = fields.get("evidence_start_time"), fields.get("evidence_end_time")
            if start is None or end is None or not evidence_note.get("text"):
                continue
            a, b = executor._time(start), executor._time(end)
            available = executor._time(evidence_note.get("available_at") or end)
            if a <= b and max(b, available) <= executor.query_time:
                spans.append((a, b, evidence_note, start, end))
        executor._frame_evidence_note_spans = spans
    spans = executor._frame_evidence_note_spans
    if not spans:
        return []
    covered = [row for row in spans if row[0] <= capture < row[1] or row[0] == capture == row[1]]

    def distance(row):
        return max(seconds_between(row[0], capture), seconds_between(capture, row[1]), 0)

    a, b, evidence_note, start, end = min(
        covered or spans,
        key=lambda row: (distance(row), seconds_between(row[1], row[0]), str(row[2]["id"])),
    )
    return [
        {
            "id": evidence_note["id"],
            "text": evidence_note["text"],
            "start_time": start,
            "end_time": end,
            "source_ids": list(evidence_note.get("source_ids", [])),
            "match": "overlapping" if covered else "nearest",
            "distance_seconds": max(seconds_between(a, capture), seconds_between(capture, b), 0),
        }
    ]


# Recent Evidence Note builder

RECENT_NOTE_PREFIX = "EVIDENCE_NOTE_RECENT_"


def evidence_note_key(evidence_note):
    return (
        str(evidence_note.get("text", "")).strip(),
        parse_timestamp(str(evidence_note["support_start_time"])),
        parse_timestamp(str(evidence_note["support_end_time"])),
    )


class EvidenceNoteRecentBuilder:
    def __init__(self, memory):
        self.parents = []
        top = {}
        for evidence_note in memory.get("evidence_note", ()):
            top.setdefault(str(evidence_note.get("event_id")), []).append(evidence_note)
        self.missing_times = 0
        for event in memory.get("events", ()):
            valid = []
            for evidence_note in event.get("evidence_note", ()) or top.get(str(event["id"]), ()):
                if not evidence_note.get("text") or evidence_note.get("retrieval_only"):
                    continue
                try:
                    key = evidence_note_key(evidence_note)
                except (KeyError, TypeError, ValueError):
                    self.missing_times += 1
                    continue
                if key[1] > key[2]:
                    continue
                valid.append((key[1], key[2], dict(evidence_note)))
            valid.sort(key=lambda row: (row[0], row[1]))
            self.parents.append(
                (
                    parse_timestamp(event["start_time"]),
                    parse_timestamp(event["end_time"]),
                    event,
                    valid,
                )
            )

    def build(self, reference_time):
        cutoff = parse_timestamp(reference_time)
        events = []
        count = 0
        for start, end, parent, evidence_note in self.parents:
            if not start <= cutoff < end:
                continue
            safe = [
                evidence_note
                for _, evidence_note_end, evidence_note in evidence_note
                if evidence_note_end < cutoff
            ]
            if not safe:
                continue
            eid = (
                RECENT_NOTE_PREFIX
                + sha256((str(parent["id"]) + "|" + reference_time).encode()).hexdigest()[:20]
            )
            rows = [
                {**deepcopy(evidence_note), "id": f"{eid}.F{i}", "event_id": eid}
                for i, evidence_note in enumerate(safe, 1)
            ]
            # Only completed notes are visible before the parent Event ends.
            events.append(
                {
                    "id": eid,
                    "summary": "Partial observations.",
                    "text": "Partial observations.",
                    "evidence_note": rows,
                    "start_time": min(safe, key=lambda f: parse_timestamp(f["support_start_time"]))[
                        "support_start_time"
                    ],
                    "end_time": max(safe, key=lambda f: parse_timestamp(f["support_end_time"]))[
                        "support_end_time"
                    ],
                    "available_at": reference_time,
                    "people": [],
                    "keywords": [],
                    "provisional": True,
                    "recent_source": "unfinished_event_evidence_note",
                    "evidence_note_recent_parent_id": str(parent["id"]),
                    "recent_frames": [],
                    "boundary_approximate": False,
                }
            )
            count += len(rows)
        return {
            "status": "evidence_note_aggregate" if events else "no_eligible_evidence_note",
            "events": events,
            "parent_count": len(events),
            "evidence_note_count": count,
            "reference_time": reference_time,
            "model_calls": 0,
        }

    def window(self, reference_time):
        result = self.build(reference_time)
        if not result["events"]:
            return None
        return min(
            (event["start_time"] for event in result["events"]), key=parse_timestamp
        ), reference_time


def evidence_note_recent_document(event):
    return "\n".join(
        str(evidence_note["text"]).strip()
        for evidence_note in event.get("evidence_note", ())
        if evidence_note.get("text")
    )


def attach_evidence_note_routes(executor):
    """Reuse existing EvidenceNote vectors/BM25 IDs, changing only query-local routing."""
    events = [
        event
        for event in executor.events.values()
        if str(event["id"]).startswith(RECENT_NOTE_PREFIX)
    ]
    if not events:
        return
    resources = executor.prepared_resources
    evidence_note = dict(resources.evidence_note)
    by_event = dict(resources.evidence_note_by_event)
    for event in events:
        parent = event["evidence_note_recent_parent_id"]
        original = {
            evidence_note_key(resources.evidence_note[fid]): fid
            for fid in resources.evidence_note_by_event.get(parent, ())
            if resources.evidence_note[fid].get("support_start_time")
            and resources.evidence_note[fid].get("support_end_time")
        }
        remapped = []
        for note in event["evidence_note"]:
            fid = original.get(evidence_note_key(note))
            if fid is None:
                raise ValueError("Safe EvidenceNote missing from embedding index: " + parent)
            row = {**note, "id": fid, "event_id": event["id"]}
            evidence_note[fid] = row
            remapped.append(row)
        event["evidence_note"] = remapped
        by_event[event["id"]] = tuple(evidence_note["id"] for evidence_note in remapped)
    executor.prepared_resources = replace(
        resources, evidence_note=evidence_note, evidence_note_by_event=by_event
    )
    executor.evidence_note_by_id = evidence_note
    executor.evidence_note_by_event = by_event


def _event_notes(event, notes):
    """Merge canonical and matched notes once, sorting by source time and ID."""
    eid = event["id"]
    notes.extend(row for row in event.get("matched_evidence_note", ()) if isinstance(row, Mapping))
    unique = {}
    for i, note in enumerate(notes):
        text = str(note.get("text", "")).strip()
        if not text or note.get("retrieval_only"):
            continue
        fid = str(note.get("id") or f"{eid}:evidence_note:{i}")
        if fid.startswith("evidence_note-"):
            fid = f"{eid}:{fid}"
        unique.setdefault(
            fid, {**note, "id": fid, "event_id": note.get("event_id") or eid, "text": text}
        )

    def order(row):
        start = row.get("support_start_time") or row.get("start_time") or event.get("start_time")
        return time_sort_key(start), row["id"]

    return sorted(unique.values(), key=order)


def project_evidence(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Expose the Events, notes and frames already selected by unified search.

    Search resolves relation constraints and loads canonical notes before merging
    components. Ledger labels follow retrieval score and ID, not display time.
    """
    rows = {event["id"]: event for event in bundle["events"]}
    for group in bundle["groups"]:
        for eid, row in group["_event_rows"].items():
            if row.get("event_hit") or row.get("evidence_note_hit"):
                rows[eid] = {**rows[eid], **row}

    def rank(event):
        return -float(event.get("_branch_retrieval_score") or 0), event["id"]

    events = []
    notes = {}
    fields = ("id", "start_time", "end_time", "provisional", "boundary_approximate", "ref_time")
    for row in sorted(rows.values(), key=rank):
        summary, canonical = event_semantics(row)
        selected = _event_notes(row, canonical)
        if not summary and not selected:
            continue
        for note in selected:
            notes.setdefault(note["id"], note)
        events.append(
            {
                **{key: row[key] for key in fields if key in row},
                "summary": summary,
                "text": summary,
                "evidence_note": selected,
                "evidence_tier": "Full" if selected else "Compact",
            }
        )

    # A Frame label is a temporal constraint. It is never a required Event row.
    return {
        "events": events,
        "evidence_note": list(notes.values()),
        "visual_occurrences": bundle["visual_occurrences"],
    }
