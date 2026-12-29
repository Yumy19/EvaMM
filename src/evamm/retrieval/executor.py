"""Shared Event and Visual retrieval primitives."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from functools import lru_cache
from typing import Any

from evamm.common.utils import (
    add_seconds,
    format_day_timestamp,
    format_like,
    normalize_memory_artifact,
    parse_axis_time,
    parse_timestamp,
    seconds_between,
)
from evamm.memory.schema import validate_memory

from . import evidence_set
from .config import AROUND_WINDOW_SECONDS, BEAM_WIDTH
from .evidence import (
    event_intervals,
    event_order_key,
    interval_matches,
    person_search_text,
)
from .index import EventFilterIndex
from .ranking import branch_states_compatible, merge_dependency_branch_states
from .tools import RetrievalCall


def parse_event_time(value: str | int | float, axis: str | None = None) -> datetime | float:
    if axis is not None:
        return parse_axis_time(value, axis)
    if isinstance(value, bool):
        raise ValueError("boolean is not a timestamp")
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return parse_timestamp(value)
    except (TypeError, ValueError):
        return float(value)


@lru_cache(maxsize=131072)
def _cached_dt(value: str | int | float, axis: str | None = None) -> datetime | float:
    """Reuse immutable timestamp parses across repeated Event scans/workers."""
    return parse_event_time(value, axis)


def _parse_range(value: str | None, axis: str | None = None):
    if value is None:
        return None
    start, end = value.split("/", 1)
    return _cached_dt(start, axis), _cached_dt(end, axis)


class MemoryExecutor:
    """Event filtering, temporal constraints and context shared by retrieval queries."""

    query_time = None
    _supplemental_event_filter_index = None
    _branch_candidate_mode = False
    _branch_dependent_mode = False
    recall_threshold_factor = 0.8

    def __init__(self, memory: dict[str, Any]):
        memory = normalize_memory_artifact(memory)
        self.memory = memory
        scope = memory.get("scope")
        self.time_axis = (
            scope.get("time_axis")
            if isinstance(scope, Mapping)
            and scope.get("time_axis") in {"real_world", "day_relative", "video_relative"}
            else None
        )
        validate_memory(memory, ignore_unknown_fields=True)
        self.events = {str(event["id"]): event for event in memory.get("events", [])}
        wearer_identity = memory.get("wearer_identity")
        self.wearer_identity = (
            wearer_identity.strip()
            if isinstance(wearer_identity, str) and wearer_identity.strip()
            else None
        )

    def _time(self, value: str | int | float):
        return _cached_dt(value, self.time_axis)

    @staticmethod
    def _offset_suffix(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        match = re.search(r"([+-]\d{2}:\d{2}|Z)$", value)
        return match[1] if match else None

    def _normalize_time_range(self, value: str | None) -> str | None:
        if value is None or value.strip().upper() == "FULL":
            return None
        if self.time_axis == "video_relative":
            return value
        start, end = value.split("/", 1)

        try:
            float(start)
            float(end)
        except ValueError:
            pass
        else:
            return value

        if self._offset_suffix(start) and self._offset_suffix(end):
            return value

        # Use the recording timezone for day-relative ranges without an offset.
        suffix = self._offset_suffix(self._published_query_time())
        if suffix is None:
            for row in [*self.events.values(), *self.visuals.values()]:
                suffix = self._offset_suffix(row.get("start_time"))
                if suffix is not None:
                    break
        if suffix is None:
            return value

        parts = [raw if self._offset_suffix(raw) else raw + suffix for raw in (start, end)]
        return "/".join(parts)

    def _event_overlaps(self, event: Mapping[str, Any], time_range: str | None) -> bool:
        parsed = _parse_range(time_range, self.time_axis)
        if parsed is None:
            return True
        return interval_matches(event, parsed, self._time)

    def _event_retrieval_overlaps(self, event: Mapping[str, Any], time_range: str | None) -> bool:
        """Match source or referenced time, preserving source availability."""
        if not self._event_overlaps(event, None):
            return False
        reference_time = self._published_query_time()
        if reference_time is not None:
            try:
                available_at = self._time(event.get("available_at", event["end_time"]))
                if available_at > self._time(reference_time):
                    return False
            except (KeyError, TypeError, ValueError):
                return False
        return self._event_overlaps(event, time_range)

    def _event_filters(self) -> EventFilterIndex:
        if not hasattr(self, "_event_filter_index"):
            self._event_filter_index = EventFilterIndex(
                self.events,
                self._time,
            )
        return self._event_filter_index

    def _event_filter_ids(self, time_range=None, *, before=None, after=None, overlap=None):
        cutoff = self._published_query_time()
        cutoff = self._time(cutoff) if cutoff is not None else None
        indexes = [self._event_filters()]
        extra = self._supplemental_event_filter_index
        if extra is not None:
            indexes.append(extra)
        parsed = _parse_range(time_range, self.time_axis)
        return frozenset().union(
            *(
                index.select(
                    parsed,
                    before=before,
                    after=after,
                    overlap=overlap,
                ).intersection(index.available_ids(cutoff))
                for index in indexes
            )
        )

    def _event_rows(self, ids):
        order = self._event_filters().order
        extra = self._supplemental_event_filter_index
        extra_order = extra.order if extra is not None else {}
        return [
            self.events[eid]
            for eid in sorted(
                ids,
                key=lambda eid: order[eid] if eid in order else extra_order[eid],
            )
        ]

    def _intersect_ranges(self, left: str | None, right: str | None) -> str | None:
        if left is None:
            return right
        if right is None:
            return left
        left_start, left_end = left.split("/", 1)
        right_start, right_end = right.split("/", 1)
        start = left_start if self._time(left_start) >= self._time(right_start) else right_start
        end = left_end if self._time(left_end) <= self._time(right_end) else right_end
        if self._time(start) >= self._time(end):
            return None
        return f"{start}/{end}"

    def _published_query_time(self) -> str | None:
        """Return the executor query cutoff on the memory's public axis."""

        value = self.query_time
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, (int, float)):
            if self.time_axis == "day_relative":
                scope = self.memory.get("scope", {})
                return format_day_timestamp(float(value), str(scope.get("timezone") or "+00:00"))
            return f"{float(value):g}"
        if isinstance(value, datetime):
            return value.isoformat()
        return None

    def _normalize_people(self, people: list[str] | None) -> list[str] | None:
        if people is None:
            return None
        aliases = {"i", "me", "myself", "我"}
        return [
            self.wearer_identity
            if self.wearer_identity and person.strip().casefold() in aliases
            else person.strip()
            for person in people
        ]

    def _event_matches_people(self, event: Mapping[str, Any], people: list[str] | None) -> bool:
        """Own participants or explicit names in this Event/EvidenceNote text."""
        normalized = self._normalize_people(people)
        if not normalized:
            return True
        event_people = {str(person).casefold() for person in event.get("people", [])}
        if any(person.casefold() in event_people for person in normalized):
            return True
        text = person_search_text(event)
        return any(
            (
                person.casefold() in text
                if re.search(r"[\u3400-\u9fff]", person)
                else re.search(r"(?<!\w)" + re.escape(person.casefold()) + r"(?!\w)", text)
                is not None
            )
            for person in normalized
            if person
        )

    def _people_scope_ids(self, people):
        """All requested people must occur in an Event or its immediate neighbors."""
        available = self._event_filter_ids()
        cache = getattr(self, "_people_neighborhoods", None)
        if cache is None:
            groups = {}
            spans = {}
            for eid in available:
                event = self.events[eid]
                day = (
                    str(event["start_time"]).split("T", 1)[0]
                    if self.time_axis != "video_relative"
                    else ""
                )
                groups.setdefault(day, []).append(eid)
                spans[eid] = (self._time(event["start_time"]), self._time(event["end_time"]))
            neighborhoods = {}
            for ids in groups.values():
                ids.sort(key=lambda eid: (spans[eid][0], eid))
                for i, eid in enumerate(ids):
                    start, end = spans[eid]
                    neighborhoods[eid] = frozenset(
                        neighbor
                        for neighbor in ids[max(0, i - 1) : i + 2]
                        if max(
                            seconds_between(start, spans[neighbor][1]),
                            seconds_between(spans[neighbor][0], end),
                        )
                        <= 300
                    )
            indexes = [self._event_filters()]
            extra = self._supplemental_event_filter_index
            if extra is not None:
                indexes.append(extra)
            cache = self._people_neighborhoods = (neighborhoods, indexes)
        neighborhoods, indexes = cache
        allowed = set(available)
        for person in self._normalize_people(people):
            hits = set().union(*(index.people_ids(person) for index in indexes))
            allowed.intersection_update(
                eid for eid, neighbors in neighborhoods.items() if neighbors & hits
            )
        return frozenset(allowed)

    def _temporal_event_scope(
        self,
        step: RetrievalCall,
        results: dict[str, dict[str, Any]],
        relative_constraints: Sequence[Mapping[str, str]],
    ) -> dict[str, Any]:
        """Intersect temporal constraints without crossing candidate paths."""
        options_by_constraint = []
        for constraint in relative_constraints:
            relation = str(constraint["relation"])
            ref = str(constraint["anchor"])
            source = evidence_set.as_evidence_set(results[ref], ref)
            events = evidence_set.events(source)
            visuals = evidence_set.visuals(source)
            constraint_options = []
            for group_index, group in enumerate(source["groups"]):
                scope = group.get("scope_time_range")
                anchors = self._context_anchors_for_group(group, events, visuals)
                # Support alone cannot anchor a search. Keep an empty branch for this path.
                for kind, anchor in anchors or [("event", None)]:
                    candidates = (
                        self._context_candidates(anchor, relation, scope, anchor_kind=kind)
                        if anchor is not None
                        else []
                    )
                    constraint_options.append(
                        {
                            "ref": ref,
                            "source_group": group_index,
                            "anchor_id": str(anchor["id"]) if anchor is not None else None,
                            "anchor_kind": kind,
                            "event_ids": [str(event["id"]) for event in candidates],
                            "state": group.get("_branch_state"),
                            "scope_time_range": scope,
                        }
                    )
            options_by_constraint.append(constraint_options)

        combinations = [[]]
        for options in options_by_constraint:
            combined = []
            for existing in combinations:
                for option in options:
                    if any(
                        prior["ref"] == option["ref"]
                        and (
                            prior["source_group"] != option["source_group"]
                            or prior["anchor_id"] != option["anchor_id"]
                        )
                        for prior in existing
                    ):
                        continue
                    if all(
                        branch_states_compatible(prior.get("state"), option.get("state"))
                        for prior in existing
                    ):
                        combined.append([*existing, option])
            combinations = combined

        available_ids = self._event_filter_ids()
        groups = []
        for combo_index, combination in enumerate(combinations):
            event_ids = set(combination[0]["event_ids"]) if combination else set()
            for option in combination[1:]:
                event_ids.intersection_update(option["event_ids"])
            event_ids.intersection_update(available_ids)
            ranges = [
                option.get("scope_time_range")
                for option in combination
                if option.get("scope_time_range")
            ]
            inherited_range = ranges[0] if ranges else None
            range_conflict = False
            for value in ranges[1:]:
                intersection = self._intersect_ranges(inherited_range, value)
                if inherited_range is not None and value is not None and intersection is None:
                    range_conflict = True
                inherited_range = intersection
            if range_conflict:
                event_ids.clear()
            anchor_ids = {
                option["ref"]: option["anchor_id"]
                for option in combination
                if option.get("anchor_id") is not None
            }
            first_anchor = next(iter(anchor_ids.values()), None)
            scope_branch = {
                "anchor_id": first_anchor,
                "anchor_kind": next(
                    (
                        option["anchor_kind"]
                        for option in combination
                        if option.get("anchor_id") == first_anchor
                    ),
                    "event",
                ),
                "event_ids": sorted(event_ids),
                "_anchor_ids_by_ref": anchor_ids,
            }
            group = evidence_set.make_group(
                f"{step.step_id}_constraint_combined.{combo_index}",
                events=[self.events[event_id] for event_id in sorted(event_ids)],
                source_steps=[step.step_id],
                scope_time_range=inherited_range,
                scope_event_ids=sorted(event_ids),
                scope_branches=[scope_branch],
                branches=[
                    {
                        "anchor_id": option["anchor_id"],
                        "anchor_kind": option["anchor_kind"],
                        "events": [],
                    }
                    for option in combination
                    if option.get("anchor_id") is not None
                ],
                reasons=[] if event_ids else ["event_scope_empty"],
            )
            states = [
                deepcopy(dict(option["state"]))
                for option in combination
                if isinstance(option.get("state"), Mapping)
            ]
            if states:
                group["_branch_state"] = states[0]
                if len(states) > 1:
                    group["_dependency_branch_states"] = states[1:]
                    merge_dependency_branch_states({"groups": [group]})
            groups.append(group)
        if not groups:
            groups.append(
                evidence_set.make_group(
                    f"{step.step_id}_constraint_combined.0",
                    source_steps=[step.step_id],
                    scope_event_ids=[],
                    scope_branches=[],
                    reasons=["event_scope_empty"],
                )
            )
        return evidence_set.rebuild(groups)

    def _unique_events(self, events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = {str(event["id"]): dict(event) for event in events if event.get("id") is not None}
        return sorted(
            rows.values(), key=lambda event: (event_order_key(event, self._time), str(event["id"]))
        )

    def _semantic_occurrence_anchor(
        self,
        event_ids: Sequence[str],
        event_lookup: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        members = [
            dict(event_lookup[str(event_id)])
            for event_id in event_ids
            if str(event_id) in event_lookup and isinstance(event_lookup[str(event_id)], Mapping)
        ]
        if not members:
            return None
        member_ids = list(dict.fromkeys(str(event["id"]) for event in members))
        start_member = min(
            members,
            key=lambda event: (self._time(event["start_time"]), str(event["id"])),
        )
        end_member = max(
            members,
            key=lambda event: (self._time(event["end_time"]), str(event["id"])),
        )
        return {
            "id": "OCC[" + ",".join(member_ids) + "]",
            "start_time": start_member["start_time"],
            "end_time": end_member["end_time"],
            "_occurrence_member_ids": member_ids,
            "_time_intervals": tuple(
                span for member in members for span in event_intervals(member, self._time)
            ),
        }

    def _evidence_note_occurrence_anchor(
        self,
        evidence_note_ids: Sequence[str],
        evidence_note_lookup: Mapping[str, Mapping[str, Any]],
        event_lookup: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any] | None:
        notes = [
            dict(evidence_note_lookup[str(evidence_note_id)])
            for evidence_note_id in evidence_note_ids
            if str(evidence_note_id) in evidence_note_lookup
            and isinstance(evidence_note_lookup[str(evidence_note_id)], Mapping)
        ]
        if not notes:
            return None

        spans: list[tuple[Any, Any]] = []
        parent_ids: list[str] = []
        for evidence_note in notes:
            parent_id = str(evidence_note.get("event_id") or "")
            if parent_id:
                parent_ids.append(parent_id)
            start = evidence_note.get("support_start_time")
            end = evidence_note.get("support_end_time")
            if start is None or end is None:
                parent = event_lookup.get(parent_id)
                if isinstance(parent, Mapping):
                    start = parent.get("start_time")
                    end = parent.get("end_time")
            if start is not None and end is not None:
                spans.append((start, end))
        if not spans:
            return None
        return {
            "id": "OCCF[" + ",".join(map(str, evidence_note_ids)) + "]",
            "start_time": min((start for start, _ in spans), key=self._time),
            "end_time": max((end for _, end in spans), key=self._time),
            "_occurrence_evidence_note_ids": list(dict.fromkeys(map(str, evidence_note_ids))),
            "_occurrence_parent_event_ids": list(dict.fromkeys(parent_ids)),
            "_time_intervals": tuple((self._time(start), self._time(end)) for start, end in spans),
        }

    def _context_anchors_for_group(
        self,
        group: Mapping[str, Any],
        event_lookup: Mapping[str, Mapping[str, Any]],
        visual_lookup: Mapping[str, Mapping[str, Any]],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Resolve structural targets; occurrence core defines its anchor."""

        if "_visual_anchor_event_ids" in group:
            return [
                ("event", dict(event_lookup[event_id]))
                for event_id in group["_visual_anchor_event_ids"]
                if event_id in event_lookup
            ]
        roles = group.get("selection_roles")
        anchors: list[tuple[str, dict[str, Any]]] = []
        if isinstance(roles, Mapping):
            evidence_note_lookup = evidence_set.notes(
                {
                    "evidence_note": [],
                    "groups": [group],
                }
            )
            evidence_note_occurrence_groups = roles.get("selected_evidence_note_occurrence_groups")
            evidence_note_metadata_present = evidence_note_occurrence_groups is not None
            if isinstance(evidence_note_occurrence_groups, Sequence) and not isinstance(
                evidence_note_occurrence_groups, (str, bytes)
            ):
                for occurrence in evidence_note_occurrence_groups:
                    if not isinstance(occurrence, Mapping):
                        continue
                    core_evidence_note_ids = [
                        str(value)
                        for value in occurrence.get(
                            "core_evidence_note_ids",
                            occurrence.get("evidence_note_ids", ()),
                        )
                    ]
                    anchor = self._evidence_note_occurrence_anchor(
                        core_evidence_note_ids, evidence_note_lookup, event_lookup
                    )
                    if anchor is not None:
                        anchors.append(("evidence_note_occurrence", anchor))

            occurrence_groups = roles.get("selected_event_occurrence_groups")
            occurrence_metadata_present = (
                occurrence_groups is not None or evidence_note_metadata_present
            )
            if isinstance(occurrence_groups, Sequence) and not isinstance(
                occurrence_groups, (str, bytes)
            ):
                for occurrence in occurrence_groups:
                    if not isinstance(occurrence, Mapping):
                        continue
                    core_ids = [
                        str(value)
                        for value in occurrence.get(
                            "core_event_ids",
                            occurrence.get("event_ids", ()),
                        )
                    ]
                    anchor = self._semantic_occurrence_anchor(core_ids, event_lookup)
                    if anchor is not None:
                        anchors.append(("occurrence", anchor))

            if not occurrence_metadata_present:
                occurrence_cores = roles.get("selected_event_occurrence_cores")
                if isinstance(occurrence_cores, Sequence) and not isinstance(
                    occurrence_cores, (str, bytes)
                ):
                    occurrence_metadata_present = True
                    for core_ids in occurrence_cores:
                        if not isinstance(core_ids, Sequence) or isinstance(core_ids, (str, bytes)):
                            continue
                        anchor = self._semantic_occurrence_anchor(
                            [str(value) for value in core_ids],
                            event_lookup,
                        )
                        if anchor is not None:
                            anchors.append(("occurrence", anchor))

            # Only target occurrences define temporal boundaries.
            if not occurrence_metadata_present:
                selected_evidence_note_ids = [
                    str(value) for value in roles.get("selected_evidence_note_ids", ())
                ]
                if selected_evidence_note_ids:
                    anchor = self._evidence_note_occurrence_anchor(
                        selected_evidence_note_ids, evidence_note_lookup, event_lookup
                    )
                    if anchor is not None:
                        anchors.append(("evidence_note_occurrence", anchor))
                for event_id in roles.get("selected_event_ids", ()):
                    event = event_lookup.get(str(event_id))
                    if isinstance(event, Mapping):
                        anchors.append(("event", dict(event)))

            for visual_id in roles.get("selected_visual_occurrence_ids", ()):
                item = visual_lookup.get(str(visual_id))
                if isinstance(item, Mapping):
                    anchors.append(("visual", dict(item)))
            return anchors

        if group.get("focus") == "visual":
            for visual_id in group.get("visual_occurrence_ids", ()):
                item = visual_lookup.get(str(visual_id))
                if isinstance(item, Mapping):
                    anchors.append(("visual", dict(item)))
        else:
            for event_id in group.get("event_ids", ()):
                event = event_lookup.get(str(event_id))
                if isinstance(event, Mapping):
                    anchors.append(("event", dict(event)))
        return anchors

    def _pool_from_ids(
        self, ids: Sequence[str], inherited_range: str | None, explicit_range: str | None
    ) -> list[dict[str, Any]]:
        if not inherited_range and not explicit_range:
            return [self.events[str(eid)] for eid in ids if str(eid) in self.events]
        combined_range = self._intersect_ranges(inherited_range, explicit_range)
        if combined_range is None and inherited_range and explicit_range:
            return []
        allowed = self._event_filter_ids(combined_range)
        return [self.events[str(eid)] for eid in ids if str(eid) in allowed]

    def _event(
        self,
        step: RetrievalCall,
        results: dict[str, dict[str, Any]],
    ):
        query = step.args["query"]
        search_kwargs = {}
        if self._branch_candidate_mode:
            search_kwargs["top_k"] = (
                min(self.event_top_k, BEAM_WIDTH) if self.event_top_k else BEAM_WIDTH
            )
        elif self._branch_dependent_mode:
            search_kwargs["top_k"] = self.event_top_k
        explicit_range = self._normalize_time_range(step.args.get("time_range"))
        explicit_people = self._normalize_people(step.args.get("people"))
        if step.args.get("keywords"):
            search_kwargs["keywords"] = tuple(dict.fromkeys(step.args["keywords"]))
        relative_constraints = step.args.get("relative_constraints", ())
        retries = 0

        def search(
            pool: list[dict[str, Any]] | None,
            people: list[str] | None,
            time_range: str | None,
        ):
            nonlocal retries
            matches, match_details = self._search_events(
                query,
                time_range,
                pool=pool,
                people=people,
                **search_kwargs,
            )
            if not matches and pool is not None and pool:
                matches, match_details = self._search_events(
                    query,
                    time_range,
                    pool=pool,
                    people=people,
                    recall=True,
                    **search_kwargs,
                )
                retries += 1
            elif not matches and pool is None:
                matches, match_details = self._search_events(
                    query,
                    time_range,
                    people=people,
                    recall=True,
                    **search_kwargs,
                )
                retries += 1
            if people:
                matches.sort(
                    key=lambda item: (
                        not self._event_matches_people(item[1], people),
                        -item[0],
                        self._time(item[1]["start_time"]),
                        str(item[1]["id"]),
                    )
                )
            return matches, match_details

        if not relative_constraints:
            matches, match_details = search(None, explicit_people, explicit_range)
            result = {
                "type": "EventSet",
                "events": [event for _, event in matches],
                "visual_occurrences": [],
                "branches": [],
                "event_matches": match_details,
                "scope_time_range": explicit_range,
                "scope_people": explicit_people,
            }
            if not matches:
                evidence_set.mark_insufficient(result, "event_empty")
            return result, retries

        source = self._temporal_event_scope(step, results, relative_constraints)
        planned = []
        global_pool = {}
        for group in source.get("groups", ()):
            people = explicit_people or self._normalize_people(group.get("scope_people"))
            pool = self._pool_from_ids(
                group.get("_scope_event_ids", ()),
                group.get("scope_time_range"),
                explicit_range,
            )
            planned.append((group, people, pool))
            global_pool.update({str(event["id"]): event for event in pool})
        hints = {tuple(people or ()) for _, people, pool in planned if pool}
        if len(hints) == 1:
            shared_people = list(next(iter(hints))) or None
        else:
            shared_people = (
                list(dict.fromkeys(person for _, people, _ in planned for person in (people or ())))
                or None
            )
        matches, match_details = (
            search(list(global_pool.values()), shared_people, None) if global_pool else ([], [])
        )

        anchor_events = {}
        anchor_visuals = {}
        for ref in step.refs:
            source_result = evidence_set.as_evidence_set(results[ref], ref)
            anchor_events.update(evidence_set.events(source_result))
            anchor_visuals.update(evidence_set.visuals(source_result))
        output_groups = []
        for index, (group, people, pool) in enumerate(planned):
            pool_ids = {str(event["id"]) for event in pool}
            events = [event for _, event in matches if str(event["id"]) in pool_ids]
            if not events:
                continue
            if people:
                events.sort(key=lambda event: not self._event_matches_people(event, people))
            matched_ids = {str(event["id"]) for event in events}
            local_match_details = [
                row for row in match_details if str(row.get("event_id")) in matched_ids
            ]
            branches = []
            dependency_visuals = {}
            for source_branch in group.get("branches", ()):
                branch = deepcopy(source_branch)
                branch["events"] = events
                branch["event_matches"] = local_match_details
                anchor_id = str(branch.get("anchor_id"))
                anchor = anchor_events.get(anchor_id) or self.events.get(anchor_id)
                if anchor is not None:
                    branch["anchor_event"] = deepcopy(anchor)
                if branch.get("anchor_kind") == "visual" and anchor_id in anchor_visuals:
                    dependency_visuals[anchor_id] = anchor_visuals[anchor_id]
                branches.append(branch)
            output = evidence_set.make_group(
                f"{step.step_id}.{index}",
                events=events,
                visuals=list(dependency_visuals.values()),
                focus="event",
                source_steps=[step.step_id],
                scope_time_range=self._intersect_ranges(
                    group.get("scope_time_range"), explicit_range
                ),
                scope_people=people,
                branches=branches,
                selection_roles={
                    "selected_event_ids": [str(event["id"]) for event in events],
                    "support_event_ids": [],
                    "selected_visual_occurrence_ids": [],
                    "support_visual_occurrence_ids": [],
                    "support_anchor_ids": list(dependency_visuals),
                },
            )
            if isinstance(group.get("_branch_state"), Mapping):
                output["_branch_state"] = deepcopy(dict(group["_branch_state"]))
            output["relation_scope"] = {
                "relation": " & ".join(str(c["relation"]) for c in relative_constraints),
                "source_candidate_count": len(pool),
                "target_count": len(events),
            }
            output_groups.append(output)
        if not output_groups:
            output_groups.append(
                evidence_set.make_group(
                    f"{step.step_id}.0",
                    source_steps=[step.step_id],
                    scope_time_range=explicit_range,
                    scope_people=explicit_people,
                    scope_event_ids=[],
                    scope_branches=[],
                    selection_roles={
                        "selected_event_ids": [],
                        "support_event_ids": [],
                        "selected_visual_occurrence_ids": [],
                        "support_visual_occurrence_ids": [],
                        "support_anchor_ids": [],
                    },
                    reasons=["event_empty"],
                )
            )
        result = evidence_set.rebuild(output_groups)
        if not matches:
            evidence_set.mark_insufficient(result, "event_empty")
        return result, retries

    def _context_candidates(
        self,
        anchor: Mapping[str, Any],
        relation: str,
        inherited_range: str | None,
        *,
        anchor_kind: str = "event",
    ) -> list[dict[str, Any]]:
        """Find Events satisfying a relation constraint within the inherited scope."""
        if relation == "AROUND":
            lower = add_seconds(self._time(anchor["start_time"]), -AROUND_WINDOW_SECONDS)
            # Clamp the derived window, not user-specified timestamps. Day-relative
            # midnight is offset from UTC, so zero is only correct for video time.
            if self.time_axis == "video_relative":
                lower = max(0.0, lower)
            elif self.time_axis == "day_relative":
                zone = self._offset_suffix(anchor["start_time"]) or "+00:00"
                lower = max(self._time(f"DAY1T00:00:00{zone}"), lower)
            start = format_like(lower, str(anchor["start_time"]))
            end = format_like(
                add_seconds(self._time(anchor["end_time"]), AROUND_WINDOW_SECONDS),
                str(anchor["end_time"]),
            )
            time_range = self._intersect_ranges(f"{start}/{end}", inherited_range)
            if time_range is None:
                return []
            ids = self._event_filter_ids(time_range) - {str(anchor["id"])}
            return self._event_rows(ids)
        if anchor_kind in {"occurrence", "evidence_note_occurrence"}:
            related = {
                str(value)
                for value in anchor.get(
                    "_occurrence_member_ids"
                    if anchor_kind == "occurrence"
                    else "_occurrence_parent_event_ids",
                    (),
                )
            }
        else:
            related = {str(anchor["id"])} if str(anchor["id"]) in self.events else set()
        if relation in {"BEFORE", "AFTER"}:
            ids = (
                self._event_filter_ids(
                    inherited_range,
                    before=anchor if relation == "BEFORE" else None,
                    after=anchor if relation == "AFTER" else None,
                )
                - related
            )
            return self._unique_events(self._event_rows(ids))
        return []

    def _public_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: deepcopy(event[key])
            for key in (
                "id",
                "start_time",
                "end_time",
                "available_at",
                "raw_ptr",
                "people",
                "keywords",
                "summary",
                "event_summary",
                "background",
                "evidence_note",
                "text",
                "matched_evidence_note",
                "event_hit",
                "evidence_note_hit",
                "event_with_evidence_note",
                "provisional",
                "recent_source",
                "recent_window",
                "recent_frames",
                "boundary_approximate",
                "ref_time",
            )
            if key in event
        }

    def _public_branch(self, branch: Mapping[str, Any]):
        result = {
            key: deepcopy(value)
            for key, value in branch.items()
            if key not in {"events", "anchor_event"}
        }
        result["events"] = [
            self._public_event(event)
            for event in branch.get("events", ())
            if isinstance(event, Mapping)
        ]
        anchor = branch.get("anchor_event")
        if isinstance(anchor, Mapping):
            result["anchor_event"] = self._public_event(anchor)
        return result

    def _public_result(self, result: dict[str, Any]):
        normalized = evidence_set.as_evidence_set(result, "public")
        public = {
            "type": "EvidenceSet",
            "events": [self._public_event(event) for event in normalized.get("events", ())],
            "visual_occurrences": [
                {
                    **{
                        key: deepcopy(item[key])
                        for key in (
                            "id",
                            "key",
                            "description",
                            "start_time",
                            "end_time",
                            "raw_ptr",
                        )
                        if key in item
                    },
                    # Preserve the established trace schema after removing crop/auxiliary state.
                    "bbox": None,
                    "support_raw_ptrs": [],
                    **(
                        {
                            **{
                                key: deepcopy(item[key])
                                for key in ("capture_time", "evidence_kind")
                                if key in item
                            },
                            "frame_context_times": {},
                            **{
                                key: deepcopy(item[key])
                                for key in (
                                    "frame_event_context",
                                    "frame_evidence_note_context",
                                )
                                if key in item
                            },
                        }
                        if item.get("evidence_kind") == "retrieved_frame_candidate"
                        else {}
                    ),
                }
                for item in normalized.get("visual_occurrences", ())
            ],
            "groups": [],
        }
        if normalized.get("evidence_note"):
            public["evidence_note"] = [
                deepcopy(dict(evidence_note))
                for evidence_note in normalized.get("evidence_note", ())
                if isinstance(evidence_note, Mapping)
            ]
        for key in ("scope_time_range", "scope_people", "coverage"):
            if key in normalized:
                public[key] = deepcopy(normalized[key])
        for group in normalized.get("groups", ()):
            row = {
                key: deepcopy(value)
                for key, value in group.items()
                if key
                not in {
                    "_event_rows",
                    "_evidence_note_rows",
                    "_visual_rows",
                    "_scope_event_ids",
                    "_scope_branches",
                    "_scope_event_rows",
                    "_inheritable_people_scope",
                    "_frame_scope_intervals",
                    "evidence_insufficient_reasons",
                    "_branch_state",
                    "_dependency_branch_states",
                }
            }
            row["branches"] = [
                self._public_branch(branch)
                for branch in group.get("branches", ())
                if isinstance(branch, Mapping)
            ]
            public["groups"].append(row)
        return public
