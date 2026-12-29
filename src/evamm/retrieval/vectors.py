"""Prepare shared indexes and search Event, Evidence Note, and frame vectors."""

from __future__ import annotations

import re
import time
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

from evamm.common.utils import format_day_timestamp, seconds_between

from . import evidence_set
from .config import AROUND_WINDOW_SECONDS, BRANCH_RELATIVE_THRESHOLD, RETRIEVAL_OPTIONS
from .evidence import event_order_key, event_semantics, frame_evidence_note_context
from .executor import MemoryExecutor, parse_event_time
from .index import (
    EventFilterIndex,
    FaissDenseIndex,
    HybridTextIndex,
    Vector,
    cosine,
    event_document,
)
from .ranking import branch_states_compatible

if TYPE_CHECKING:
    from .frame_index import FrameIndex


@dataclass(frozen=True)
class PreparedVectorResources:
    """Evaluation-level immutable retrieval resources shared by all questions."""

    base_executor: MemoryExecutor
    memory: dict[str, Any]
    dimensions: int
    event_index: FaissDenseIndex
    evidence_note_index: FaissDenseIndex | None
    evidence_note: Mapping[str, Mapping[str, Any]]
    evidence_note_by_event: Mapping[str, tuple[str, ...]]
    text_index: HybridTextIndex


def prepare_vector_resources(
    memory: dict[str, Any],
    payload: Mapping[str, Any],
    *,
    timing_callback: Callable[[str, float], None] | None = None,
) -> PreparedVectorResources:
    """Normalize/validate once, then build exact CPU FAISS indexes once."""
    stage_started = time.monotonic()

    def report_stage(label: str) -> None:
        nonlocal stage_started
        now = time.monotonic()
        if timing_callback is not None:
            timing_callback(label, now - stage_started)
        stage_started = now

    dimensions = payload["dimensions"]

    prepared = MemoryExecutor(memory)
    normalized_memory = prepared.memory
    report_stage("memory normalization and validation")
    prepared._event_filters()
    report_stage("Event time and people indexes")
    canonical_event_ids = [str(row["id"]) for row in normalized_memory.get("events", ())]
    event_index = FaissDenseIndex.build(
        canonical_event_ids,
        payload["event_vectors"],
        dimensions=dimensions,
    )
    report_stage("Event FAISS")
    notes = payload["evidence_note_memory"]["evidence_note"]
    evidence_note_index = FaissDenseIndex.build(
        [row["id"] for row in notes], payload["evidence_note_vectors"], dimensions=dimensions
    )
    evidence_note = {str(row["id"]): dict(row) for row in notes}
    by_event: dict[str, list[str]] = {}
    for note_id, row in evidence_note.items():
        by_event.setdefault(str(row["event_id"]), []).append(note_id)
    evidence_note_by_event = {eid: tuple(ids) for eid, ids in by_event.items()}
    report_stage("Evidence Note FAISS")
    return PreparedVectorResources(
        base_executor=prepared,
        memory=normalized_memory,
        dimensions=dimensions,
        event_index=event_index,
        evidence_note_index=evidence_note_index,
        evidence_note=evidence_note,
        evidence_note_by_event=evidence_note_by_event,
        text_index=HybridTextIndex(
            {
                "event": {
                    str(row["id"]): event_document(row)
                    for row in normalized_memory.get("events", ())
                },
                "evidence_note": {
                    note_id: row["text"].strip() for note_id, row in evidence_note.items()
                },
            }
        ),
    )


class FrameVectorMemoryExecutor(MemoryExecutor):
    """Search Event and Note embeddings and retrieve frames from the video index."""

    def __init__(
        self,
        resources: PreparedVectorResources,
        *,
        query_time: str | int | float,
        query_vectors: Mapping[str, list[float]],
        relative_threshold: float = 0.0,
        event_relative_threshold: float | None = None,
        evidence_note_relative_threshold: float | None = None,
        event_min_similarity: float = RETRIEVAL_OPTIONS["event_min_similarity"],
        evidence_note_min_similarity: float = RETRIEVAL_OPTIONS["evidence_note_min_similarity"],
        event_top_k: int = RETRIEVAL_OPTIONS["event_top_k"],
        supplemental_events: Sequence[Mapping[str, Any]] = (),
        supplemental_event_vectors: Mapping[str, Vector] | None = None,
    ) -> None:
        if event_top_k < 0:
            raise ValueError("Event top-k must be nonnegative")
        base = resources.base_executor
        self.memory = base.memory
        self.time_axis = base.time_axis
        self.events = base.events
        self._event_filter_index = base._event_filters()
        self.visuals = {}
        self.wearer_identity = base.wearer_identity
        self.event_top_k = event_top_k
        self.query_time = parse_event_time(query_time, self.time_axis)
        self.supplemental_event_vectors = {
            str(event_id): vector for event_id, vector in (supplemental_event_vectors or {}).items()
        }
        supplemental_rows = [
            dict(row)
            for row in supplemental_events
            if isinstance(row, Mapping) and row.get("id") is not None
        ]
        if supplemental_rows:
            # Only query-local additions need a private copy of the shared lookup tables.
            self.events = dict(self.events)
            for row in supplemental_rows:
                event_id = str(row["id"])
                if event_id in self.events:
                    raise ValueError(f"supplemental Event ID collides with memory: {event_id}")
                if event_id not in self.supplemental_event_vectors:
                    raise ValueError(f"supplemental Event {event_id} has no embedding")
                self.events[event_id] = row
            self._supplemental_event_filter_index = EventFilterIndex(
                {str(row["id"]): row for row in supplemental_rows},
                self._time,
                offset=len(base.events),
            )
        self._ordered_event_evidence_note = {}
        self.prepared_resources = resources
        self.text_index = resources.text_index
        self.evidence_note_by_id = resources.evidence_note
        self.evidence_note_by_event = resources.evidence_note_by_event
        self.query_vectors = query_vectors
        self.event_relative_threshold = (
            float(relative_threshold)
            if event_relative_threshold is None
            else float(event_relative_threshold)
        )
        self.evidence_note_relative_threshold = (
            float(relative_threshold)
            if evidence_note_relative_threshold is None
            else float(evidence_note_relative_threshold)
        )
        self.event_min_similarity = float(event_min_similarity)
        self.evidence_note_min_similarity = float(evidence_note_min_similarity)

    def _event_evidence_note_rows(self, event_id: str) -> tuple[Mapping[str, Any], ...]:
        """Reuse ordered immutable EvidenceNote rows within this query's executor."""
        event_id = str(event_id)
        cache = self._ordered_event_evidence_note
        if event_id in cache:
            return cache[event_id]
        event = self.events.get(event_id)
        if event is None:
            return ()
        if event.get("provisional") is True:
            evidence_note = [
                row for row in event.get("evidence_note", ()) if isinstance(row, Mapping)
            ]
        else:
            evidence_note = [
                self.evidence_note_by_id[evidence_note_id]
                for evidence_note_id in self.evidence_note_by_event.get(str(event_id), ())
                if evidence_note_id in self.evidence_note_by_id
                and self.evidence_note_by_id[evidence_note_id].get("retrieval_only") is not True
            ]

        def evidence_note_order(row: Mapping[str, Any], index: int) -> tuple[int, Any, int]:
            value = row.get("support_start_time")
            if value is not None:
                try:
                    return (0, self._time(value), index)
                except (TypeError, ValueError):
                    pass
            return (1, 0, index)

        ordered = tuple(
            row
            for _, row in sorted(
                enumerate(evidence_note), key=lambda item: evidence_note_order(item[1], item[0])
            )
        )
        cache[event_id] = ordered
        return ordered

    def get_event_evidence(self, event_id: str) -> dict[str, Any] | None:
        """Return an independently mutable Event and its time-ordered EvidenceNote."""
        event = self.events.get(str(event_id))
        if event is None:
            return None
        return {
            "event": deepcopy(dict(event)),
            "evidence_note": deepcopy(list(self._event_evidence_note_rows(event_id))),
        }

    def _public_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        event_id = event.get("id")
        if (
            event_id is not None
            and str(event_id) in self.events
            and str(event_id) in self.evidence_note_by_event
        ):
            result = super()._public_event(
                {key: value for key, value in event.items() if key != "evidence_note"}
            )
            result["evidence_note"] = deepcopy(list(self._event_evidence_note_rows(str(event_id))))
        else:
            result = super()._public_event(event)
        return result

    def _query_vector(self, text: str) -> Vector:
        if text not in self.query_vectors:
            raise KeyError(f"missing query vector for {text!r}")
        vector = self.query_vectors[text]
        if not isinstance(vector, list):
            raise TypeError("FAISS backend requires dense query vectors")
        return vector

    def _event_scores(self, query: str, event_ids: Sequence[str]) -> dict[str, float]:
        ids = [str(value) for value in event_ids]
        query_vector = self._query_vector(query)
        scores: dict[str, float] = {}
        indexed = [
            event_id
            for event_id in ids
            if event_id in self.prepared_resources.event_index.row_by_id
        ]
        if indexed:
            scores.update(self.prepared_resources.event_index.score_subset(query_vector, indexed))
        for event_id in ids:
            vector = self.supplemental_event_vectors.get(event_id)
            if vector is not None:
                scores[event_id] = cosine(query_vector, vector)
        missing = [event_id for event_id in ids if event_id not in scores]
        if missing:
            raise KeyError(f"missing Event vectors: {missing}")
        return scores

    def _evidence_note_scores(
        self, query: str, evidence_note_ids: Sequence[str]
    ) -> dict[str, float]:
        resources = self.prepared_resources
        ids = [str(value) for value in evidence_note_ids]
        if resources.evidence_note_index is None or not ids:
            return {}
        vector = self._query_vector(query)
        return resources.evidence_note_index.score_subset(vector, ids)

    def _event_overlaps(self, event, time_range):
        available_at = self._time(event.get("available_at", event["end_time"]))
        return available_at <= self.query_time and super()._event_overlaps(event, time_range)

    def _people_relative_pass_ids(
        self,
        rows: Sequence[Mapping[str, Any]],
        scores: Mapping[str, float],
        people: list[str] | None,
        absolute_floor: float,
        relative_threshold: float,
        matches_people: Callable[[Mapping[str, Any]], bool] | None = None,
    ) -> set[str]:
        """Return person rows that pass their own unchanged relative cutoff."""

        if not people:
            return set()
        predicate = matches_people or (lambda row: self._event_matches_people(row, people))
        subset = [
            str(row["id"])
            for row in rows
            if row.get("id") is not None and str(row["id"]) in scores and predicate(row)
        ]
        if not subset:
            return set()
        best_score = max(float(scores[item_id]) for item_id in subset)
        cutoff = max(float(absolute_floor), best_score * float(relative_threshold))
        return {item_id for item_id in subset if float(scores[item_id]) >= cutoff}

    def _search_events(
        self,
        query,
        time_range,
        pool=None,
        people=None,
        *,
        recall=False,
        top_k: int | None = None,
        keywords=(),
    ):
        """Merge Event and Evidence Note hits before applying the Event limit."""
        limit = self.event_top_k if top_k is None else top_k
        allowed = self._event_filter_ids(time_range)
        if people:
            allowed = allowed.intersection(self._people_scope_ids(people))
        eligible = (
            self._event_rows(allowed)
            if pool is None
            else [event for event in pool if str(event["id"]) in allowed]
        )
        event_ids = [str(event["id"]) for event in eligible]
        raw_event_scores = self._event_scores(query, event_ids)
        lexical_query = " ".join(keywords) if keywords else query
        # Recent Events share dense normalization but have no BM25 entry.
        scored = self.text_index.fuse("event", lexical_query, raw_event_scores)
        threshold = self.event_min_similarity
        relative_threshold = self.event_relative_threshold
        if self._branch_candidate_mode:
            relative_threshold = min(relative_threshold, BRANCH_RELATIVE_THRESHOLD)
        if recall:
            threshold *= self.recall_threshold_factor
            relative_threshold *= self.recall_threshold_factor

        source_rows = {
            "committed": [event for event in eligible if event.get("provisional") is not True],
            "provisional": [event for event in eligible if event.get("provisional") is True],
        }
        semantic_pass_ids: set[str] = set()
        people_pass_ids: set[str] = set()
        for source, rows in source_rows.items():
            ids = [str(event["id"]) for event in rows if str(event["id"]) in scored]
            if not ids:
                continue
            # Apply only the absolute threshold to provisional Events.
            source_cutoff = threshold
            if source != "provisional":
                source_best = max(float(scored[event_id]) for event_id in ids)
                source_cutoff = max(threshold, source_best * relative_threshold)
            semantic_pass_ids.update(
                event_id for event_id in ids if float(scored[event_id]) >= source_cutoff
            )
            source_people_ids = self._people_relative_pass_ids(
                rows, scored, people, threshold, relative_threshold
            )
            people_pass_ids.update(source_people_ids)
        resources = self.prepared_resources
        evidence_note_ids = [
            evidence_note_id
            for event_id in event_ids
            for evidence_note_id in resources.evidence_note_by_event.get(event_id, ())
        ]
        raw_evidence_note_scores = self._evidence_note_scores(query, evidence_note_ids)
        evidence_note_scores = self.text_index.fuse(
            "evidence_note", lexical_query, raw_evidence_note_scores
        )
        evidence_note_floor = self.evidence_note_min_similarity * (
            self.recall_threshold_factor if recall else 1.0
        )
        evidence_note_rows_by_event: dict[str, list[tuple[float, Mapping[str, Any]]]] = {}
        for evidence_note_id, score in evidence_note_scores.items():
            row = resources.evidence_note.get(evidence_note_id)
            if row is None:
                continue
            evidence_note_rows_by_event.setdefault(str(row["event_id"]), []).append((score, row))
        evidence_note_best = {
            event_id: max(score for score, _ in rows)
            for event_id, rows in evidence_note_rows_by_event.items()
        }

        evidence_note_rows = [
            resources.evidence_note[evidence_note_id]
            for evidence_note_id in evidence_note_ids
            if evidence_note_id in resources.evidence_note
        ]
        note_relative_threshold = (
            min(
                self.evidence_note_relative_threshold,
                BRANCH_RELATIVE_THRESHOLD,
            )
            if self._branch_candidate_mode
            else self.evidence_note_relative_threshold
        )
        evidence_note_people_pass_ids = self._people_relative_pass_ids(
            evidence_note_rows,
            evidence_note_scores,
            people,
            evidence_note_floor,
            note_relative_threshold,
            matches_people=lambda evidence_note: (
                self._event_matches_people(
                    self.events.get(str(evidence_note.get("event_id")), {}), people
                )
                or self._event_matches_people({"text": str(evidence_note.get("text", ""))}, people)
            ),
        )

        event_matches = sorted(
            (
                (scored[str(event["id"])], event)
                for event in eligible
                if (str(event["id"]) in semantic_pass_ids or str(event["id"]) in people_pass_ids)
            ),
            key=lambda item: (
                -item[0],
                event_order_key(item[1], self._time),
                str(item[1]["id"]),
            ),
        )
        event_core_ids = {str(event["id"]) for _, event in event_matches}
        match_details = [
            {
                "event_id": str(event["id"]),
                "similarity": round(
                    max(score, evidence_note_best.get(str(event["id"]), float("-inf"))), 4
                ),
                "evidence_note_hit": False,
            }
            for score, event in event_matches
        ]

        best_evidence_note_score = max(evidence_note_scores.values(), default=0.0)
        evidence_note_relative_cutoff = best_evidence_note_score * (note_relative_threshold)
        evidence_note_cutoff = max(evidence_note_floor, evidence_note_relative_cutoff)
        # A matching note can retrieve an Event even when its summary scores poorly.
        evidence_note_route_ids = {
            event_id
            for event_id, score in evidence_note_best.items()
            if (
                (
                    score >= evidence_note_cutoff
                    or any(
                        str(row.get("id")) in evidence_note_people_pass_ids
                        for _, row in evidence_note_rows_by_event.get(event_id, ())
                    )
                )
                and event_id in self.events
            )
        }
        ranked_evidence_note_events = sorted(
            evidence_note_route_ids,
            key=lambda event_id: (
                -evidence_note_best[event_id],
                event_order_key(self.events[event_id], self._time),
                event_id,
            ),
        )
        evidence_note_only_ids = [
            event_id for event_id in ranked_evidence_note_events if event_id not in event_core_ids
        ]

        event_by_id = {str(event["id"]): event for event in eligible}

        def with_matched_evidence_note(event: Mapping[str, Any]) -> dict[str, Any]:
            event_id = str(event["id"])
            result = dict(event)
            ranked = sorted(
                evidence_note_rows_by_event.get(event_id, ()),
                key=lambda item: (-item[0], str(item[1].get("id", ""))),
            )
            person_evidence_note_hit = any(
                str(row.get("id")) in evidence_note_people_pass_ids for _, row in ranked
            )

            def evidence_note_payload(score: float, row: Mapping[str, Any]) -> dict[str, Any]:
                return {
                    "id": str(row["id"]),
                    "event_id": str(row.get("event_id", event_id)),
                    "text": str(row.get("text", "")),
                    "evidence_form": row.get("evidence_form"),
                    "score": round(float(score), 6),
                    "source_ids": list(row.get("source_ids", ())),
                    "context_source_ids": list(row.get("context_source_ids", ())),
                    **(
                        {
                            "support_start_time": row["support_start_time"],
                            "support_end_time": row["support_end_time"],
                        }
                        if row.get("support_start_time") is not None
                        and row.get("support_end_time") is not None
                        else {}
                    ),
                }

            if ranked and (ranked[0][0] >= evidence_note_cutoff or person_evidence_note_hit):
                matched = [
                    (score, row)
                    for score, row in ranked
                    if row.get("retrieval_only") is not True
                    and (
                        score >= evidence_note_cutoff
                        or str(row.get("id")) in evidence_note_people_pass_ids
                    )
                ]
                if matched:
                    result["matched_evidence_note"] = [
                        evidence_note_payload(score, row) for score, row in matched
                    ]

            return result

        combined: dict[str, tuple[float, dict[str, Any]]] = {}
        for score, event in event_matches:
            event_id = str(event["id"])
            row = dict(event)
            row["event_hit"] = True
            row["evidence_note_hit"] = event_id in evidence_note_route_ids
            combined[event_id] = (max(score, evidence_note_best.get(event_id, float("-inf"))), row)

        for event_id in evidence_note_only_ids:
            event = event_by_id.get(event_id)
            if event is None:
                continue
            row = dict(event)
            row["event_hit"] = False
            row["evidence_note_hit"] = True
            score = max(scored.get(event_id, float("-inf")), evidence_note_best[event_id])
            combined[event_id] = (score, row)
            match_details.append(
                {
                    "event_id": event_id,
                    "similarity": round(score, 4),
                    "evidence_note_hit": True,
                }
            )

        for score, row in combined.values():
            row["_branch_retrieval_score"] = score

        matches = list(combined.values())
        if limit and len(matches) > limit:
            matches = sorted(
                matches,
                key=lambda pair: (
                    -pair[0],
                    event_order_key(pair[1], self._time),
                    str(pair[1]["id"]),
                ),
            )[:limit]
        # Expand note payloads only for retained Events.
        for position, (score, row) in enumerate(matches):
            row = with_matched_evidence_note(row)
            matches[position] = (score, row)
            event_id = str(row["id"])
            if event_id in self.events:
                row["evidence_note"] = deepcopy(list(self._event_evidence_note_rows(event_id)))
                summary, evidence_note = event_semantics(row)
                packet = f"[{event_id}]: {summary}"
                if evidence_note:
                    packet += "; " + "; ".join(
                        str(evidence_note["text"]) for evidence_note in evidence_note
                    )
                row["event_with_evidence_note"] = packet
        kept_ids = {str(event["id"]) for _, event in matches}
        return matches, [row for row in match_details if row["event_id"] in kept_ids]

    def _frame_event_context(self, item):
        if not hasattr(self, "_frame_event_spans"):
            self._frame_event_spans = [
                (self._time(event["start_time"]), self._time(event["end_time"]), event)
                for event in self.events.values()
                if self._time(event["end_time"]) <= self.query_time
                and self._time(event.get("available_at") or event["end_time"]) <= self.query_time
            ]
        capture = self._timeline.capture_times[str(item["id"])]
        overlaps = [
            (start, end, event)
            for start, end, event in self._frame_event_spans
            if start <= capture < end
        ]
        if not overlaps:
            item["frame_evidence_note_context"] = {
                str(item["raw_ptr"]): frame_evidence_note_context(self, capture)
            }
            return []
        overlaps.sort(key=lambda row: (seconds_between(row[1], row[0]), str(row[2]["id"])))
        context = []
        for _, _, event in overlaps[:2]:
            summary = " ".join(event_semantics(event)[0].split())
            context.append(
                {
                    "id": str(event["id"]),
                    "start_time": event["start_time"],
                    "end_time": event["end_time"],
                    "summary": summary,
                }
            )
        return context

    def _visual(self, step, results, *, top_k: int):
        result, retries = self._visual_frames(step, results, top_k=top_k)
        source = evidence_set.as_evidence_set(result, step.step_id)
        for group in source.get("groups", ()):
            owners = {}
            for frame_id in evidence_set.selected_visual_ids_for_group(group):
                frame = group.get("_visual_rows", {}).get(frame_id)
                if frame is None:
                    continue
                if not hasattr(self, "_frame_event_spans"):
                    self._frame_event_context(frame)
                capture = self._timeline.capture_times[frame_id]
                # Only actual frame hits can anchor a search.
                for start, end, event in self._frame_event_spans:
                    if start <= capture < end or start == end == capture:
                        owners[str(event["id"])] = event
            rows = sorted(
                owners.values(),
                key=lambda event: (self._time(event["start_time"]), str(event["id"])),
            )
            ids = [str(event["id"]) for event in rows]
            group["_visual_anchor_event_ids"] = ids
            group["event_ids"] = ids
            group["_event_rows"] = {str(event["id"]): event for event in rows}
            group["_scope_event_ids"] = ids
        metadata = {
            key: value
            for key, value in source.items()
            if key not in {"type", "events", "visual_occurrences", "groups"}
        }
        return evidence_set.rebuild(source["groups"], metadata), retries

    def _visual_frames(self, step, results, *, top_k: int):
        self._visual_people_scope = None
        people = self._normalize_people(step.args.get("people"))
        if people:
            allowed = self._people_scope_ids(people)
            self._visual_people_scope = [self.events[eid] for eid in allowed if eid in self.events]
        try:
            return self._visual_frames_in_scope(step, results, top_k=top_k)
        finally:
            self._visual_people_scope = None

    def _visual_frames_in_scope(self, step, results, *, top_k: int):
        during_ref = step.args.get("during")
        relative_constraints = step.args.get("relative_constraints", ())
        explicit = self._normalize_time_range(step.args.get("time_range"))
        if during_ref is None and not relative_constraints:
            candidates = [
                frame for frame in self.visuals.values() if self._frame_in_range(frame, explicit)
            ]
            frames = self._rank_frames(step.args["query"], candidates, top_k=top_k)
            group = evidence_set.make_group(
                f"{step.step_id}.0",
                visuals=frames,
                focus="visual",
                source_steps=[step.step_id],
                scope_time_range=explicit,
            )
            result = evidence_set.rebuild(
                [group], {"scope_time_range": explicit, "scope_people": None, "branches": []}
            )
            if not frames:
                reasons = [
                    "visual_empty",
                    "visual_similarity_empty" if candidates else "visual_scope_empty",
                ]
                group["evidence_insufficient_reasons"] = reasons
                result["_evidence_insufficient_reasons"] = reasons
            return result, 0

        ordered = self._timeline.ordered
        times = self._timeline.times

        def public_time(value):
            if self.frame_index.meta.get("time_axis") == "video_relative":
                return str(float(value))
            return format_day_timestamp(float(value), str(self.frame_index.meta["timezone"]))

        def candidate_branches(ref):
            source = evidence_set.as_evidence_set(results[ref], ref)
            rows = evidence_set.events(source)
            output = []
            for group_index, group in enumerate(source.get("groups", ())):
                candidate_ids = evidence_set.target_ids_for_group(group)
                if not candidate_ids:
                    candidate_ids = list(
                        dict.fromkeys(str(value) for value in group.get("event_ids", ()))
                    )
                state = group.get("_branch_state")
                for candidate_id in candidate_ids:
                    event = rows.get(str(candidate_id)) or self.events.get(str(candidate_id))
                    if isinstance(event, Mapping):
                        output.append(
                            {
                                "candidate_id": str(candidate_id),
                                "state": state,
                                "event": dict(event),
                                "group_id": f"{ref}.{group_index}",
                            }
                        )
            return output

        constraints = []
        if during_ref is not None:
            branches = candidate_branches(during_ref)
            constraints.append(("DURING", during_ref, branches))
        for constraint in relative_constraints:
            relation = str(constraint["relation"])
            ref = str(constraint["anchor"])
            constraints.append((relation, ref, candidate_branches(ref)))

        def frame_window(kind, branch):
            anchor = branch.get("event")
            if not isinstance(anchor, Mapping):
                return None
            start = float(self._time(anchor["start_time"]))
            end = float(self._time(anchor["end_time"]))
            if kind == "BEFORE":
                return 0.0, end
            if kind == "AFTER":
                return start, float(self.query_time)
            if kind == "AROUND":
                lower = start - AROUND_WINDOW_SECONDS
                if self.time_axis == "video_relative":
                    lower = max(0.0, lower)
                return lower, end + AROUND_WINDOW_SECONDS
            return start, end

        choices = []
        for kind, ref, branches in constraints:
            choices.append(
                [
                    {"kind": kind, "ref": ref, **branch, "window": frame_window(kind, branch)}
                    for branch in branches
                ]
            )
        combinations = [[]]
        for options in choices:
            combined = []
            for existing in combinations:
                for option in options:
                    if any(
                        prior["ref"] == option["ref"]
                        and prior["candidate_id"] != option["candidate_id"]
                        for prior in existing
                    ):
                        continue
                    if all(
                        branch_states_compatible(prior.get("state"), option.get("state"))
                        for prior in existing
                    ):
                        combined.append([*existing, option])
            combinations = combined

        planned = []
        all_candidates = {}
        memberships = {}
        for combination in combinations:
            if not combination or any(item["window"] is None for item in combination):
                continue
            left = max(0.0, *(item["window"][0] for item in combination))
            right = min(float(self.query_time), *(item["window"][1] for item in combination))
            if explicit:
                start, end = explicit.split("/", 1)
                left, right = (
                    max(left, float(self._time(start))),
                    min(right, float(self._time(end))),
                )
            # Include point Events at the anchor and exclude ordinary interval ends.
            point = any(
                item["kind"] == "DURING" and item["window"][0] == item["window"][1]
                for item in combination
            )
            if explicit:
                point = point or self._time(start) == self._time(end)
            if right < left or (right == left and not point):
                continue
            if right == left and not all(
                a <= left < b or (item["kind"] == "DURING" and a == b == left)
                for item in combination
                for a, b in [item["window"]]
            ):
                continue
            ranges = [(public_time(left), public_time(right))]
            begin, end = bisect_left(times, left), bisect_left(times, right)
            if right == left:
                end = begin + int(begin < len(times) and times[begin] == left)
            candidates = {
                item_id: self.visuals[item_id]
                for capture, item_id in ordered[begin:end]
                if capture <= self.query_time
            }
            during_ids = {
                str(item["candidate_id"]) for item in combination if item["kind"] == "DURING"
            }
            support_ids = during_ids or self._event_filter_ids(
                "/".join(ranges[0]),
            )
            rows = [
                self.events[eid]
                for eid in sorted(support_ids)
                if eid in self.events
                and self._event_retrieval_overlaps(self.events[eid], "/".join(ranges[0]))
            ]
            branch_id = f"{step.step_id}.{len(planned)}"
            for item in candidates.values():
                memberships.setdefault(str(item["raw_ptr"]), []).append(branch_id)
            all_candidates.update(candidates)
            support_events = self._unique_events(rows)
            planned.append((branch_id, combination, support_events, ranges, candidates))

        selected = (
            self._rank_frames(
                step.args["query"],
                list(all_candidates.values()),
                top_k=top_k,
                scope_branches=memberships,
            )
            if all_candidates
            else []
        )
        groups = []
        for branch_id, combination, rows, ranges, candidates in planned:
            visuals = [
                {k: v for k, v in item.items() if k != "_frame_scope_branches"}
                for item in selected
                if str(item["id"]) in candidates
                and branch_id in item.get("_frame_scope_branches", ())
            ]
            group = evidence_set.make_group(
                branch_id,
                events=rows if visuals else [],
                visuals=visuals,
                focus="visual",
                source_steps=[step.step_id],
                scope_time_range=explicit,
                scope_event_ids=[],
                reasons=[] if visuals else ["visual_empty", "visual_scope_empty"],
            )
            # Support text cannot extend the search interval.
            group["_frame_scope_intervals"] = ranges
            states = [
                deepcopy(dict(item["state"]))
                for item in combination
                if isinstance(item.get("state"), Mapping)
            ]
            if states:
                group["_branch_state"] = states[0]
                if len(states) > 1:
                    group["_dependency_branch_states"] = states[1:]
            groups.append(group)
        result = evidence_set.rebuild(groups)
        if not selected:
            evidence_set.mark_insufficient(result, "visual_scope_empty")
        return result, 0

    def configure_frame_index(
        self,
        frame_index: FrameIndex,
        encode_text: Callable[[str], Any],
    ) -> None:
        frame_day = str(frame_index.meta.get("day", "")).upper()
        query_match = re.search(r"DAY\d+", str(self._published_query_time() or ""), re.IGNORECASE)
        video_axis = (
            frame_index.meta.get("time_axis") == "video_relative"
            and self.memory.get("scope", {}).get("time_axis") == "video_relative"
        )
        if not video_axis and (
            not frame_day
            or query_match is None
            or query_match.group(0).upper() not in frame_index.indexed_days
        ):
            raise ValueError(
                f"frame index supports {','.join(sorted(frame_index.indexed_days)) or 'one day'} only; "
                f"query time is {self._published_query_time()!r}"
            )
        scope = self.memory.get("scope")
        stream_id = (
            scope.get("stream_id") if isinstance(scope, Mapping) else self.memory.get("stream_id")
        )
        if stream_id and str(stream_id) != str(frame_index.meta.get("stream_id")):
            raise ValueError(
                f"frame index stream {frame_index.meta.get('stream_id')!r} "
                f"does not match memory stream {stream_id!r}"
            )

        self.frame_index = frame_index
        self._encode_frame_query = cache(encode_text)
        self._timeline = frame_index.timeline
        self.visuals = self._timeline.visuals

    def _frame_in_range(self, frame, time_range):
        capture = self._timeline.capture_times[frame["id"]]
        if capture > self.query_time:
            return False
        if time_range is None:
            return True
        start, end = time_range.split("/", 1)
        return self._time(start) <= capture < self._time(end)

    def _rank_frames(
        self,
        query: str,
        occurrences: list[dict[str, Any]],
        *,
        top_k: int,
        scope_branches: Mapping[str, Sequence[str]] | None = None,
    ) -> list[dict[str, Any]]:
        scope = getattr(self, "_visual_people_scope", None)
        if scope is not None:
            intervals = []
            for start, end in sorted(
                (self._time(e["start_time"]), self._time(e["end_time"])) for e in scope
            ):
                if intervals and start <= intervals[-1][1]:
                    intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
                else:
                    intervals.append((start, end))
            starts = [start for start, _ in intervals]

            def allowed(item):
                capture = self._timeline.capture_times[str(item["id"])]
                i = bisect_right(starts, capture) - 1
                return i >= 0 and capture < intervals[i][1]

            occurrences = [item for item in occurrences if allowed(item)]
        if not occurrences:
            return []
        query_text = query.strip()
        vector = self._encode_frame_query(query_text)
        raw_ptrs = {str(item["raw_ptr"]) for item in occurrences}
        frame_scope_branches = None
        if scope_branches is not None:
            frame_scope_branches = {
                str(raw_ptr): list(branches)
                for raw_ptr, branches in scope_branches.items()
                if str(raw_ptr) in raw_ptrs
            }
        result = self.frame_index.search(
            vector,
            query_time=self._published_query_time(),
            allowed_frame_ids=raw_ptrs,
            scope_branches=frame_scope_branches,
            mode="window_max_nms",
            top_k=top_k,
            bucket_seconds=5.0,
            nms_seconds=15.0,
        )
        by_raw_ptr = {str(item["raw_ptr"]): item for item in occurrences}
        ranked = []
        for candidate in result["candidates"]:
            item = dict(by_raw_ptr[str(candidate["raw_ptr"])])
            item["_frame_scope_branches"] = list(candidate.get("scope_branches", ()))
            item["frame_id"] = candidate["frame_id"]
            item["frame_score"] = float(candidate["score"])
            item["frame_rank"] = int(candidate["rank"])
            item["frame_event_context"] = {str(item["raw_ptr"]): self._frame_event_context(item)}
            ranked.append(item)
        return ranked
