"""Render search paths, Events and interleaved visual evidence for the agent."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from evamm.common.utils import parse_timestamp

from .config import (
    format_video_time,
    is_video_presentation,
)
from .evidence import evidence_note_time_fields, time_sort_key


def format_time(start: Any, end: Any = None) -> str:
    """Compact display only; source timestamps retain their original precision."""
    if is_video_presentation():
        return format_video_time(start, end)

    def readable(value):
        value = str(value)
        match = re.fullmatch(
            r"(DAY\d+T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?", value, re.I
        )
        return match[1].upper() if match else value

    first = readable(start)
    last = readable(end) if end is not None else first
    return first if first == last else first + "–" + last


def event_block(event: Mapping[str, Any], local_id: str, query_time: Any = None) -> str:
    """Render the Event header and any referenced times."""
    start = event.get("start_time", "")
    end = event.get("end_time")
    if query_time is not None and end is not None:
        cutoff = time_sort_key(query_time)
        if time_sort_key(start) <= cutoff < time_sort_key(end):
            end = query_time
    when = format_time(start, end)
    tag = " [CURRENT, partial]" if event.get("provisional") else ""
    boundary = "; approximate boundary" if event.get("boundary_approximate") else ""
    refs = "; ".join(
        format_time(row["start_time"], row["end_time"]) for row in event.get("ref_time", ())
    )
    referenced = f"\nMentioned time: {refs}" if refs else ""
    return f"### {local_id}{tag} | {when}{boundary}{referenced}\n{event.get('summary', '')}"


def make_answerer_text(question: str, choices: Mapping[str, str], bundle: Mapping[str, Any]) -> str:
    choice_text = "\n".join(f"- **{key}.** {value}" for key, value in choices.items())
    return f"# Question\n\n{question}\n\n## Choices\n\n{choice_text}\n\n{bundle['_evidence_text']}"


# Path and visual display formatting


def path_lines(ledger):
    by_search = {}
    for path in ledger.search_paths.values():
        nodes = {node["id"]: node for node in path["nodes"]}
        relations = []
        for edge in path["relations"]:
            anchor = edge.get("anchor_frame_label") or ledger.labels.get(edge["anchor_id"])
            if not anchor:
                continue
            relation = edge["relation"].lower().replace("_", " ")
            if nodes[edge["node"]]["type"] == "visual":
                frame = ledger.frame_labels.get(path.get("frame_raw_ptr"))
                if not frame:
                    continue
                scope = {
                    "during": "within",
                    "before": "within or before",
                    "after": "within or after",
                }.get(relation, relation)
                relations.append(f"{frame} {scope} {anchor}")
            else:
                event = ledger.labels.get(path["bindings"].get(edge["node"]))
                if not event:
                    continue
                basis = ""
                if edge.get("temporal_witnesses"):
                    basis = (
                        " (video time)" if edge.get("source_time_match") else " (mentioned time)"
                    )
                duration = ""
                if relation in {"before", "after"} and edge.get("temporal_witnesses"):
                    witness = next(
                        (
                            w
                            for w in edge["temporal_witnesses"]
                            if w["target_basis"] == w["anchor_basis"] == "source_time"
                        ),
                        edge["temporal_witnesses"][0],
                    )
                    left, right = witness["target_interval"], witness["anchor_interval"]
                    earlier, later = (left, right) if relation == "before" else (right, left)
                    start, end = time_sort_key(earlier[1]), time_sort_key(later[0])
                    if start[0] == end[0] == 0:
                        gap = max(0, int(end[1] - start[1]))
                        hours, seconds = divmod(gap, 3600)
                        minutes, seconds = divmod(seconds, 60)
                        duration = (
                            "".join(
                                f"{n}{unit}"
                                for n, unit in ((hours, "h"), (minutes, "m"), (seconds, "s"))
                                if n
                            )
                            or "0s"
                        )
                        duration += " "
                relations.append(f"{event} {duration}{relation} {anchor}{basis}")
        if relations:
            ref = path["search_ref"]
            by_search.setdefault(ref, {})["; ".join(dict.fromkeys(relations))] = None
    if not by_search:
        return []
    lines = ["## Evidence paths"]
    for ref, paths in by_search.items():
        lines.append(f"Search {ref[1:]}")
        lines.extend(f"- {path}" for path in paths)
    return lines


def prepare_visual_view(ledger, visible, executor, history, visual_round, runtime):
    """Group frames with visible Events. Unified search keeps historical notes intact."""
    visible["_current_priority_event_ids"] = sorted(ledger.current_events | ledger.selected_events)
    pointers = {}
    for item in visible["visual_occurrences"]:
        ptr = item.get("raw_ptr")
        if ptr in history:
            pointers[ptr] = item
    groups, matched = {}, {}
    cutoff = parse_timestamp(runtime["reference_time"])
    for ptr, retrieved_round in history.items():
        item = pointers.get(ptr)
        if item is None:
            continue
        timestamp = item.get("capture_time", item.get("source_time", item.get("start_time")))
        contexts = item.get("frame_event_context", {}).get(ptr, [])
        eid = next((str(e["id"]) for e in contexts if str(e["id"]) in ledger.visible_events), None)
        group = groups.setdefault(
            eid or ptr,
            {
                "kind": "event_link" if eid else "unlinked",
                "source_id": eid or ptr,
                "source": {"event_id": eid, "event_label": ledger.labels.get(eid)},
                "frames": [],
            },
        )
        frame = {
            "frame_id": ptr,
            "time": timestamp,
            "visual_age": visual_round - retrieved_round,
            "evidence_note_ids": [],
            "current_call": item["id"] in visible.get("_current_visual_ids", []),
        }
        if eid:
            evidence = executor.get_event_evidence(eid)
            for evidence_note in evidence["evidence_note"] if evidence else []:
                fields = evidence_note_time_fields(evidence_note)
                start, end = fields.get("evidence_start_time"), fields.get("evidence_end_time")
                if start is None or end is None:
                    continue
                start, end = parse_timestamp(start), parse_timestamp(end)
                capture = parse_timestamp(timestamp)
                available = (
                    parse_timestamp(evidence_note["available_at"])
                    if evidence_note.get("available_at")
                    else end
                )
                if (start <= capture < end or start == capture == end) and max(
                    end, available
                ) <= cutoff:
                    matched.setdefault(eid, {})[evidence_note["id"]] = evidence_note
                    frame["evidence_note_ids"].append(evidence_note["id"])
        group["frames"].append(frame)
    protected = ledger.dependency_anchors()
    states = {}
    for event in visible["events"]:
        eid = event["id"]
        age = len(ledger.calls) - 1 - ledger.last_seen[eid]
        if eid in protected:
            event["evidence_note"] = [
                f for f in ledger.evidence_note.values() if f.get("event_id") == eid
            ]
            state = "anchor_full"
        elif age >= 1:
            state = "historical"
        else:
            state = "current"
        states[eid] = {
            "age": age,
            "state": state,
            "visible_evidence_note_ids": [f["id"] for f in event["evidence_note"]],
        }
    visible["evidence_note"] = list(
        {f["id"]: f for event in visible["events"] for f in event["evidence_note"]}.values()
    )
    visible["events"].sort(key=lambda e: (time_sort_key(e.get("start_time")), e["id"]))
    visible["_event_image_groups"] = list(groups.values())
    visible["_evidence_text"] = ledger.render(visible, runtime=runtime)
    return {
        "event_age_states": states,
        "protected_dependency_anchor_ids": sorted(protected),
        "time_matched_evidence_note_ids": {eid: sorted(rows) for eid, rows in matched.items()},
        "other_retrieval_event_ids": sorted(ledger.events),
    }


def group_visual_content(text, by_frame, bundle):
    """Emit chronological Event cards with inline images."""
    pattern = r"(?ms)^### (Event[1-9]\d*)(?=\s|\||$)[^\n]*\n.*?(?=^#{1,3} |\Z)"
    cards = {m[1]: m[0].strip() for m in re.finditer(pattern, text)}
    prefix = re.sub(pattern, "", text)
    prefix = prefix.strip()
    output, emitted = [{"type": "text", "text": prefix}], set()
    groups = {
        g["source"].get("event_id"): g
        for g in bundle["_event_image_groups"]
        if g["source"].get("event_id")
    }

    def images(group):
        event_label = group["source"].get("event_label")
        for row in sorted(group["frames"], key=lambda r: (time_sort_key(r["time"]), r["frame_id"])):
            ptr = row["frame_id"]
            if ptr in emitted or ptr not in by_frame:
                continue
            emitted.add(ptr)
            meta, block = by_frame[ptr]
            meta["text_source_id"] = group["source_id"]
            for item in block:
                if event_label and item.get("type") == "text":
                    head, sep, refs = item.get("text", "").partition(" | Events ")
                    if sep:
                        refs = [x.strip() for x in refs.split(",") if x.strip() != event_label]
                        item = {
                            **item,
                            "text": head + (" | Events " + ", ".join(refs) if refs else ""),
                        }
                output.append(item)

    priority = set(bundle["_current_priority_event_ids"])
    entries = [
        (
            int(event["id"] in priority),
            time_sort_key(event.get("start_time")),
            ("event", event["id"]),
            [event],
        )
        for event in bundle["events"]
    ]
    for group in bundle["_event_image_groups"]:
        if not group["source"].get("event_id"):
            current = any(frame.get("current_call") for frame in group["frames"])
            time = min(time_sort_key(frame["time"]) for frame in group["frames"])
            entries.append((int(current), time, ("unlinked", group["source_id"]), group))
    for _, _, key, rows in sorted(entries, key=lambda entry: entry[:3]):
        if key[0] == "unlinked":
            images(rows)
            continue
        for row in rows:
            eid = row["id"]
            label = bundle["_event_labels"][eid]
            if label in cards:
                output.append({"type": "text", "text": cards[label]})
            if eid in groups:
                images(groups[eid])
    for meta, block in by_frame.values():
        if meta["frame_id"] not in emitted:
            output.extend(block)
    return output, [meta for meta, _ in by_frame.values()]
