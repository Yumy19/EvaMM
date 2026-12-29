"""Construct, merge and read grouped search results in stable evidence order."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def make_group(
    group_id: str,
    *,
    events=None,
    visuals=None,
    focus="event",
    source_steps=None,
    scope_time_range=None,
    scope_people=None,
    inheritable_people_scope=False,
    branches=None,
    scope_event_ids=None,
    scope_branches=None,
    selection_roles=None,
    reasons=None,
) -> dict[str, Any]:
    events = list(events or [])
    visuals = list(visuals or [])
    group = {
        "group_id": group_id,
        "focus": focus,
        "source_steps": list(source_steps or []),
        "event_ids": [str(event["id"]) for event in events],
        "visual_occurrence_ids": [str(item["id"]) for item in visuals],
        "scope_time_range": scope_time_range,
        "scope_people": scope_people,
        "branches": list(branches or []),
        "evidence_insufficient_reasons": list(reasons or []),
        "_event_rows": {str(event["id"]): event for event in events},
        "_visual_rows": {str(item["id"]): item for item in visuals},
    }
    if inheritable_people_scope:
        group["_inheritable_people_scope"] = True
    if scope_event_ids is not None:
        group["_scope_event_ids"] = list(dict.fromkeys(str(value) for value in scope_event_ids))
    if scope_branches is not None:
        group["_scope_branches"] = deepcopy(scope_branches)
    if selection_roles is not None:
        group["selection_roles"] = deepcopy(selection_roles)
    return group


def as_evidence_set(result: dict[str, Any], group_id: str) -> dict[str, Any]:
    if result.get("type") == "EvidenceSet":
        return result
    events = list(result.get("events", []))
    visuals = list(result.get("visual_occurrences", []))
    group = make_group(
        f"{group_id}.0",
        events=events,
        visuals=visuals,
        focus="visual" if result.get("type") == "VisualOccurrenceSet" else "event",
        source_steps=[group_id],
        scope_time_range=result.get("scope_time_range"),
        scope_people=result.get("scope_people"),
        branches=result.get("branches", []),
        scope_event_ids=result.get("_scope_event_ids"),
        scope_branches=result.get("_scope_branches"),
        reasons=result.get("_evidence_insufficient_reasons", []),
    )
    normalized = dict(result)
    normalized.update(type="EvidenceSet", events=events, visual_occurrences=visuals, groups=[group])
    return normalized


def _selected_rows(group, rows_key, ids_key):
    # Build the membership set once, preserving the insertion order of the source rows.
    selected = set(map(str, group.get(ids_key, ())))
    return {str(key): row for key, row in group.get(rows_key, {}).items() if str(key) in selected}


def rebuild(
    groups: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
):
    event_rows: dict[str, dict[str, Any]] = {}
    evidence_note_rows: dict[str, dict[str, Any]] = {}
    visual_rows: dict[str, dict[str, Any]] = {}
    for group in groups:
        event_rows.update(_selected_rows(group, "_event_rows", "event_ids"))
        evidence_note_rows.update(_selected_rows(group, "_evidence_note_rows", "evidence_note_ids"))
        visual_rows.update(_selected_rows(group, "_visual_rows", "visual_occurrence_ids"))
    result = {
        "type": "EvidenceSet",
        "events": list(event_rows.values()),
        "visual_occurrences": list(visual_rows.values()),
        "groups": groups,
    }
    if evidence_note_rows:
        result["evidence_note"] = list(evidence_note_rows.values())
    if metadata:
        result.update(metadata)
    return result


def _ids(result, rows_key, ids_key):
    ids = [str(row["id"]) for row in result.get(rows_key, ())]
    for group in result.get("groups", ()):
        ids.extend(map(str, group.get(ids_key, ())))
    return list(dict.fromkeys(ids))


def event_ids(result: Mapping[str, Any]) -> list[str]:
    return _ids(result, "events", "event_ids")


def evidence_note_ids(result: Mapping[str, Any]) -> list[str]:
    return _ids(result, "evidence_note", "evidence_note_ids")


def visual_ids(result: Mapping[str, Any]) -> list[str]:
    return _ids(result, "visual_occurrences", "visual_occurrence_ids")


def target_ids_for_group(group: Mapping[str, Any]) -> list[str]:
    if "_visual_anchor_event_ids" in group:
        return list(group["_visual_anchor_event_ids"])
    roles = group.get("selection_roles")
    if roles is None:
        return list(dict.fromkeys(map(str, group.get("event_ids", ()))))
    if roles.get("selected_event_ids"):
        return list(dict.fromkeys(map(str, roles["selected_event_ids"])))

    selected = set(map(str, roles.get("selected_evidence_note_ids", ())))
    parents = (
        str(row["event_id"])
        for key, row in group.get("_evidence_note_rows", {}).items()
        if str(key) in selected and row.get("event_id") is not None
    )
    return list(dict.fromkeys(parents))


def _rows(result, rows_key, group_key):
    """Prefer the result row, then the first occurrence in group order."""
    rows = {str(row["id"]): dict(row) for row in result.get(rows_key, ())}
    for group in result.get("groups", ()):
        for key, row in group.get(group_key, {}).items():
            rows.setdefault(str(key), dict(row))
        if rows_key == "events":
            for branch in group.get("branches", ()):
                anchor = branch.get("anchor_event")
                if anchor is not None:
                    rows.setdefault(str(anchor["id"]), dict(anchor))
                for event in branch.get("events", ()):
                    rows.setdefault(str(event["id"]), dict(event))
    return rows


def events(result: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return _rows(result, "events", "_event_rows")


def notes(result: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return _rows(result, "evidence_note", "_evidence_note_rows")


def visuals(result: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return _rows(result, "visual_occurrences", "_visual_rows")


def selected_visual_ids_for_group(group: Mapping[str, Any]) -> list[str]:
    roles = group.get("selection_roles")
    if roles is not None:
        ids = roles.get("selected_visual_occurrence_ids", ())
    elif group.get("focus") == "visual":
        ids = group.get("visual_occurrence_ids", ())
    else:
        return []
    return list(dict.fromkeys(map(str, ids)))


def has_selected_targets(result: Mapping[str, Any]) -> bool:
    for group in result.get("groups", ()):
        roles = group.get("selection_roles")
        if roles is None:
            if group.get("event_ids") or group.get("visual_occurrence_ids"):
                return True
        elif (
            roles.get("selected_event_ids")
            or roles.get("selected_evidence_note_ids")
            or roles.get("selected_visual_occurrence_ids")
        ):
            return True
    return False


def mark_insufficient(result: dict[str, Any], reason: str):
    reasons = list(result.get("_evidence_insufficient_reasons", []))
    if reason not in reasons:
        reasons.append(reason)
    result["_evidence_insufficient_reasons"] = reasons
    for group in result.get("groups", []):
        if not group.get("event_ids") and not group.get("visual_occurrence_ids"):
            group_reasons = list(group.get("evidence_insufficient_reasons", []))
            if reason not in group_reasons:
                group_reasons.append(reason)
            group["evidence_insufficient_reasons"] = group_reasons
    return result


def evidence_failure_reasons(result: Mapping[str, Any]) -> list[str]:
    reasons = [str(value) for value in result.get("_evidence_insufficient_reasons", ())]
    groups = result.get("groups", ())
    if groups and not any(
        group.get("event_ids") or group.get("visual_occurrence_ids") for group in groups
    ):
        for group in groups:
            reasons.extend(map(str, group.get("evidence_insufficient_reasons", ())))
        reasons.append("root:empty")
    elif not groups and not event_ids(result) and not visual_ids(result):
        reasons.append("root:empty")
    return list(dict.fromkeys(reasons))
