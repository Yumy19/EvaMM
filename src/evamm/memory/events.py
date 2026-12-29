"""Build evidence_note-preserving Fine Events with cross-window continuation."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, Protocol

from evamm.common.prompts import EGOLIFE_MEMORY_PROMPT
from evamm.common.utils import (
    add_seconds,
    explicit_person_name,
    format_axis_time,
    format_day_timestamp,
    is_placeholder_event_text,
    is_time_only_event_text,
    normalize_entity,
    normalize_event_record,
    normalize_event_stage_data,
    normalize_wearer_text,
    parse_memory_axis_time as parse_axis_time,
    seconds_between,
    stable_id,
)
from evamm.common.video import resize_model_jpeg

from .config import BuildConfig
from .evidence import EvidenceItem, EvidenceWindow


class JsonGenerator(Protocol):
    def generate_json(self, **kwargs: Any) -> dict[str, Any]: ...


EVIDENCE_NOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["text", "evidence_refs", "context_evidence_refs"],
    "properties": {
        "text": {
            "type": "string",
            "minLength": 1,
            "description": "A complete, self-contained information unit; keep connected exchanges or action sequences together while preserving meaningful details.",
        },
        "evidence_refs": {
            "type": "array",
            "items": {
                "type": "string",
                "pattern": "^(caption|transcript|frame|ocr)_[0-9]{4,}$",
            },
            "minItems": 1,
            "description": "Prompt-local fresh direct-evidence references supporting this evidence_note.",
        },
        "context_evidence_refs": {
            "type": "array",
            "items": {"type": "string", "pattern": "^context_[0-9]{4,}$"},
            "description": "Earlier raw dialogue resolving participants/objects; [] if unnecessary.",
        },
    },
}


EVENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["fine_events", "open_frontier_fine_indices"],
    "properties": {
        "fine_events": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "evidence_note",
                    "event_evidence_refs",
                    "context_evidence_refs",
                    "summary",
                    "people",
                    "continued_from_frontier_indices",
                    "continuation_evidence_refs",
                ],
                "properties": {
                    "evidence_note": {
                        "type": "array",
                        "items": EVIDENCE_NOTE_SCHEMA,
                        "description": "Evidence notes covering all distinct meaningful claims in the observations, including secondary details.",
                    },
                    "event_evidence_refs": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "pattern": "^(caption|transcript|frame|ocr)_[0-9]{4,}$",
                        },
                        "description": (
                            "Fresh direct refs grounding the Event when evidence_note is empty; "
                            "otherwise [] unless the summary needs additional support."
                        ),
                    },
                    "context_evidence_refs": {
                        "type": "array",
                        "items": {"type": "string", "pattern": "^context_[0-9]{4,}$"},
                        "description": "Earlier raw dialogue grounding Event referents; [] if unnecessary.",
                    },
                    "summary": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Concise, accurate overview of the whole Event's central activity and any defining outcome.",
                    },
                    "people": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Identified participants supported by this Event contribution.",
                    },
                    "continued_from_frontier_indices": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 0},
                        "maxItems": 1,
                    },
                    "continuation_evidence_refs": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "pattern": "^(caption|transcript|frame|ocr)_[0-9]{4,}$",
                        },
                        "description": (
                            "Prompt-local direct evidence refs near either side of the left "
                            "boundary supporting this Event's continuation; empty for a new Event. "
                            "Duplicate refs are removed after decoding."
                        ),
                    },
                },
            },
        },
        "open_frontier_fine_indices": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
        },
    },
}


def build_event_schema() -> dict[str, Any]:
    """Return the Event + Evidence Note model output schema (without keywords)."""
    schema = deepcopy(EVENT_SCHEMA)
    row = schema["properties"]["fine_events"]["items"]
    row["properties"]["summary"]["type"] = ["string", "null"]
    row["properties"]["summary"]["description"] = (
        "New Event: concise whole-Event summary. Continuation: null retains the prior "
        "summary; a string replaces it with an overview of the complete Event."
    )
    order = [
        "continued_from_frontier_indices",
        "continuation_evidence_refs",
        "summary",
        "people",
        "evidence_note",
        "event_evidence_refs",
        "context_evidence_refs",
    ]
    row["properties"] = {key: row["properties"][key] for key in order}
    row["required"] = order
    return schema


def _roster_mentions(text: str, config: BuildConfig) -> list[str]:
    """Return canonical roster names stated as whole names in model text."""

    return [
        person
        for person in config.roster
        if re.search(
            rf"(?<![0-9A-Za-z]){re.escape(person)}(?![0-9A-Za-z])",
            text,
            flags=re.IGNORECASE,
        )
    ]


def _evidence_note_key(evidence_note: dict[str, Any]) -> str:
    """Conservative duplicate detection; do not merge semantic paraphrases."""

    return re.sub(r"\s+", " ", str(evidence_note.get("text", "")).strip()).rstrip(" .").casefold()


def _merge_evidence_note(*evidence_note_lists: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep repeated claims separate unless their direct evidence overlaps.

    Merge only duplicate publications of the same sourced claim. Prompt-local
    evidence indices from older windows are never combined.
    """

    merged: list[dict[str, Any]] = []
    by_text: dict[str, list[dict[str, Any]]] = {}
    for notes in evidence_note_lists:
        for evidence_note in notes:
            copied = dict(evidence_note)
            key = _evidence_note_key(copied)
            if not key:
                continue
            for field in ("evidence_item_ids", "supporting_evidence_ids", "context_evidence_ids"):
                if field in copied:
                    copied[field] = list(dict.fromkeys(copied[field]))
            sources = set(
                copied.get("supporting_evidence_ids") or copied.get("evidence_item_ids") or []
            )
            matches = (
                [
                    row
                    for row in by_text.get(key, [])
                    if sources.intersection(
                        row.get("supporting_evidence_ids") or row.get("evidence_item_ids") or []
                    )
                ]
                if sources
                else []
            )
            if not matches:
                merged.append(copied)
                by_text.setdefault(key, []).append(copied)
                continue
            target = matches[0]
            # A late multi-supported evidence_note may connect two earlier copies.
            for row in [*matches[1:], copied]:
                for field in (
                    "evidence_item_ids",
                    "supporting_evidence_ids",
                    "context_evidence_ids",
                ):
                    combined = [*(target.get(field) or []), *(row.get(field) or [])]
                    if combined:
                        target[field] = list(dict.fromkeys(combined))
                if row is not copied:
                    merged.remove(row)
                    by_text[key].remove(row)
    return merged


def _canonical_person(value: str, config: BuildConfig) -> str:
    alias_map = {key.casefold(): target for key, target in config.aliases.items()}
    roster_map = {person.casefold(): person for person in config.roster}
    normalized = normalize_wearer_text(value, identity=config.wearer_identity)
    folded = normalized.strip().casefold()
    if re.fullmatch(r"person_unknown_[0-9a-f]{12}", folded):
        return folded
    if folded in alias_map:
        return alias_map[folded]
    if folded in roster_map:
        return roster_map[folded]
    named = explicit_person_name(normalized)
    if named is not None:
        return named
    return stable_id("person_unknown", normalize_entity(value) or value, length=12)


def _evidence_model_time(config: BuildConfig, value: Any) -> str:
    parsed = parse_axis_time(value, config.time_axis)
    if config.time_axis == "day_relative":
        return format_day_timestamp(float(parsed), config.timezone)
    if config.time_axis == "video_relative":
        return f"{float(parsed):.6f}s"
    raise ValueError(f"unknown time axis {config.time_axis!r}")


def _frontier_time(config: BuildConfig, value: Any) -> float:
    return parse_axis_time(value, config.time_axis)


def _frontier_raw_range(
    config: BuildConfig, start_value: Any, end_value: Any
) -> tuple[str | float, str | float, str]:
    start_time = _frontier_time(config, start_value)
    end_time = _frontier_time(config, end_value)
    if end_time <= start_time:
        end_time = add_seconds(start_time, 0.000001)
    start = format_axis_time(start_time, config.time_axis, config.timezone)
    end = format_axis_time(end_time, config.time_axis, config.timezone)
    source = config.video_dir.relative_to(config.data_dir).as_posix()
    return (
        start,
        end,
        f"video-range://{source}#start={start}&end={end}",
    )


def _closed_frontier_event(
    config: BuildConfig, prior: dict[str, Any], prior_index: int
) -> dict[str, Any]:
    """Materialize an uncontinued checkpoint row as a canonical Fine Event."""

    start, end, raw_ptr = _frontier_raw_range(
        config, prior.get("start_time"), prior.get("end_time")
    )
    evidence_note = _merge_evidence_note(list(prior.get("evidence_note", []) or []))
    text = str(prior.get("text", "")).strip() or "Observed activity"
    return {
        "id": stable_id(
            "EVT",
            config.scope_id,
            "closed_frontier",
            prior_index,
            prior.get("temp_id", ""),
            start,
            end,
            text,
        ),
        "text": text,
        "start_time": start,
        "end_time": end,
        "available_at": end,
        "raw_ptr": raw_ptr,
        "people": sorted(
            {
                _canonical_person(str(person), config)
                for person in prior.get("people", [])
                if str(person).strip()
            }
        ),
        "_construction_evidence_note": evidence_note,
        "_construction_direct_ids": list(prior.get("evidence_item_ids", [])),
        "_construction_context_ids": list(prior.get("context_evidence_ids", [])),
    }


def _prompt_evidence_ref(item: EvidenceItem, index: int) -> str:
    return f"{item.modality}_{index:04d}"


def _event_boundary_seconds(config: BuildConfig) -> float:
    """Boundary span for raw continuity context and fallback direct support."""

    return max(0.0, float(config.event_boundary_seconds))


def _event_reaches_frontier_tail(
    config: BuildConfig,
    window: EvidenceWindow,
    items: list[EvidenceItem],
    row: dict[str, Any],
) -> bool:
    if window.is_final_window:
        return True
    boundary_context_ids = set(window.boundary_context_ids)
    right_boundary = config.interval[1]
    if any(
        item.id in boundary_context_ids
        and item.sequence_id == "event_boundary_tail"
        and parse_axis_time(item.end_time, config.time_axis) >= right_boundary
        for item in items
    ):
        return True
    cutoff = add_seconds(right_boundary, -_event_boundary_seconds(config))
    return (
        max(
            parse_axis_time(items[index].end_time, config.time_axis)
            for index in row["evidence_indices"]
        )
        >= cutoff
    )


def _repair_continuation_fields(
    config: BuildConfig,
    generator: JsonGenerator,
    schema: dict[str, Any],
    previous: dict[str, Any],
    feedback: dict[str, Any],
    input_text: str,
    media_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Repair rejected continuation fields without regenerating unrelated Evidence notes."""
    fields = [
        "summary",
        "continued_from_frontier_indices",
        "continuation_evidence_refs",
        "event_evidence_refs",
        "context_evidence_refs",
    ]
    source = schema["properties"]["fine_events"]["items"]["properties"]
    targets = feedback["repair_event_indices"]
    patch_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [str(index) for index in targets],
        "properties": {
            str(index): {
                "type": "object",
                "additionalProperties": False,
                "required": fields,
                "properties": {key: deepcopy(source[key]) for key in fields},
            }
            for index in targets
        },
    }
    context = "\nEVENTS TO REPAIR\n" + json.dumps(
        {str(index): previous["fine_events"][index] for index in targets}, ensure_ascii=False
    )
    media = dict(media_kwargs)
    if "content_parts" in media:
        media["content_parts"] = [*media["content_parts"], context]
    patches = generator.generate_json(
        stage="fine_events_continuation_repair",
        model=config.model,
        instructions=(
            (config.event_instructions or EGOLIFE_MEMORY_PROMPT)
            + "\nRepair only the requested continuation and summary fields using the validation feedback. "
            "The supplied Evidence notes and other fields are read-only. Preserve their membership and content; "
            "return a summary for the complete Event if continuing, or for the current Event if separate."
        ),
        input_text=input_text + context,
        schema_name="fine_event_continuation_field_repair",
        schema=patch_schema,
        image_detail=config.image_detail,
        **media,
    )
    repaired = deepcopy(previous)
    for index in targets:
        patch = patches[str(index)]
        if set(patch) != set(fields):
            raise ValueError("continuation repair must supply exactly the permitted fields")
        repaired["fine_events"][index].update(patch)
    return repaired


def _timeline_time(row: dict[str, Any]) -> str:
    start = row["start_time"]
    if row["modality"] == "frame":
        return start
    end = row["end_time"]
    separator = "T" if "T" in start else " "
    start_day, _, _ = start.partition(separator)
    end_day, _, end_clock = end.partition(separator)
    return f"{start}–{end_clock if start_day == end_day and end_clock else end}"


def _build_window_model_inputs(
    config: BuildConfig,
    payload: dict[str, Any],
    items: list[EvidenceItem],
) -> tuple[list[tuple[str, bytes]], list[str | bytes] | None]:
    """Build interleaved timeline parts for the window MLLM call."""
    header = {
        key: value
        for key, value in payload.items()
        if key not in {"dialogue_context", "evidence_items"}
    }
    timeline_parts: list[str | bytes] = [
        json.dumps(header, ensure_ascii=False) + "\n\nPRIOR RAW CONTEXT\n"
    ]
    timeline_parts.extend(
        f"{_timeline_time(row)} [{row['ref']}] [{row['modality']}] {row['text']}\n"
        for row in payload["dialogue_context"]
    )
    timeline_parts.append("\nCURRENT DIALOGUE\n")
    timeline_parts.extend(
        f"{_timeline_time(row)} [{row['ref']}] {row.get('text', '')} "
        f"{'[boundary context]' if row.get('window_region') else ''}\n"
        for row in payload["evidence_items"]
        if row["modality"] == "transcript"
    )
    timeline_parts.append("\nVISUAL TIMELINE\n")
    for row, item in zip(payload["evidence_items"], items):
        if item.modality == "transcript":
            continue
        marker = " [boundary context]" if row.get("window_region") else ""
        timeline_parts.append(
            f"{_timeline_time(row)} [{row['ref']}]{marker} {row.get('text', '')}\n"
        )
        if item.modality == "frame" and item.image is not None:
            timeline_parts.append(resize_model_jpeg(item.image, config.max_side))
    return [], timeline_parts


def build_events_from_evidence(
    config: BuildConfig,
    window: EvidenceWindow,
    generator: JsonGenerator,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build grounded Fine Events from one multimodal processing window."""

    items = list(window.evidence_items)
    if not items:
        raise ValueError("unified Event Builder requires evidence items")
    evidence_refs = [_prompt_evidence_ref(item, index) for index, item in enumerate(items)]
    evidence_index_by_ref = {
        evidence_ref: index for index, evidence_ref in enumerate(evidence_refs)
    }
    boundary_context_ids = set(window.boundary_context_ids)
    dialogue_context_items = list(window.dialogue_context_items)
    context_by_ref = {
        f"context_{index:04d}": item for index, item in enumerate(dialogue_context_items)
    }

    def resolve_context_refs(refs: Any, direct_end: str) -> list[str]:
        if not isinstance(refs, list):
            raise ValueError("context_evidence_refs must be an array")
        unique = list(dict.fromkeys(str(ref) for ref in refs))
        if any(ref not in context_by_ref for ref in unique):
            raise ValueError("context evidence ref is outside prior raw dialogue")
        if any(
            parse_axis_time(context_by_ref[ref].end_time, config.time_axis)
            > parse_axis_time(direct_end, config.time_axis)
            for ref in unique
        ):
            raise ValueError("context evidence must precede direct support")
        return [context_by_ref[ref].id for ref in unique]

    def is_fresh_item(item: EvidenceItem) -> bool:
        return item.id not in boundary_context_ids

    def boundary_items(row: dict[str, Any]) -> list[EvidenceItem]:
        return [items[index] for index in row["evidence_indices"]]

    def boundary_values(row: dict[str, Any]) -> tuple[str, str]:
        selected = boundary_items(row)
        return (
            min(
                selected, key=lambda item: parse_axis_time(item.start_time, config.time_axis)
            ).start_time,
            max(
                selected, key=lambda item: parse_axis_time(item.end_time, config.time_axis)
            ).end_time,
        )

    all_prior_frontier = []
    for index, row in enumerate(window.prior_frontier):
        checkpoint_row = normalize_event_record(
            {key: value for key, value in dict(row).items() if key != "index"},
            identity=config.wearer_identity,
        )
        all_prior_frontier.append({"index": index, **checkpoint_row})
    prior_frontier = all_prior_frontier
    model_prior_frontier = [
        {
            "index": index,
            "start_time": _evidence_model_time(config, row.get("start_time")),
            "end_time": _evidence_model_time(config, row.get("end_time")),
            "summary": str(row.get("text", "")).strip(),
            "people": list(row.get("people", [])),
            "previously_recorded_evidence_note": [
                str(evidence_note["text"]).strip()
                for evidence_note in row.get("evidence_note", [])
                if isinstance(evidence_note, dict) and str(evidence_note.get("text", "")).strip()
            ],
        }
        for index, row in enumerate(prior_frontier)
    ]

    left_boundary = config.interval[0]
    left_cutoff = add_seconds(left_boundary, config.event_boundary_seconds)
    left_context_start = add_seconds(left_boundary, -config.event_boundary_seconds)

    def crosses_left_boundary(item: EvidenceItem) -> bool:
        return (
            item.id in boundary_context_ids
            and parse_axis_time(item.start_time, config.time_axis) < left_boundary
            and parse_axis_time(item.end_time, config.time_axis) > left_boundary
        )

    def is_head_continuity_item(item: EvidenceItem) -> bool:
        return (
            parse_axis_time(item.start_time, config.time_axis) <= left_cutoff
            and parse_axis_time(item.end_time, config.time_axis) >= left_context_start
        )

    payload = window.prompt_payload()
    payload["wearer_identity"] = config.wearer_identity
    payload.pop("available_modalities", None)
    if not payload.get("derived_hints"):
        payload.pop("derived_hints", None)
    payload["window"].pop("boundary_context_ids", None)
    payload["window"]["start_time"] = _evidence_model_time(config, left_boundary)
    payload["window"]["end_time"] = _evidence_model_time(config, config.interval[1])
    payload["window"]["boundary_seconds"] = config.event_boundary_seconds
    head_evidence_refs = [
        ref
        for ref, item in zip(evidence_refs, items)
        if not item.is_derived and is_head_continuity_item(item)
    ]
    payload["window"]["continuation_evidence_refs"] = head_evidence_refs
    payload["prior_open_frontier"] = model_prior_frontier
    context_ref_by_id = {item.id: ref for ref, item in context_by_ref.items()}
    payload["dialogue_context"] = [
        {
            "ref": ref,
            "modality": item.modality,
            "start_time": _evidence_model_time(config, item.start_time),
            "end_time": _evidence_model_time(config, item.end_time),
            "text": item.text,
        }
        for ref, item in context_by_ref.items()
    ]
    payload["evidence_items"] = [
        {
            "ref": evidence_refs[index],
            "modality": item.modality,
            "start_time": _evidence_model_time(config, item.start_time),
            "end_time": _evidence_model_time(config, item.end_time),
            **({"window_region": "boundary_context"} if not is_fresh_item(item) else {}),
            **(
                {"boundary_role": item.sequence_id}
                if item.sequence_id in {"event_boundary_head", "event_boundary_tail"}
                else {}
            ),
            **({"crosses_boundary": True} if crosses_left_boundary(item) else {}),
            **({"text": item.text} if item.text else {}),
            **(
                {"sequence_id": item.sequence_id}
                if item.sequence_id not in {"event_boundary_head", "event_boundary_tail"}
                and item.sequence_id
                else {}
            ),
        }
        for index, item in enumerate(items)
    ]

    schema = build_event_schema()
    # The model marks each open Event inline. Checkpoints store its index.
    event_schema = schema["properties"]["fine_events"]["items"]
    event_schema["properties"]["is_open"] = {
        "type": "boolean",
        "description": "This Event's activity is still ongoing at the window end.",
    }
    event_schema["required"].append("is_open")
    del schema["properties"]["open_frontier_fine_indices"]
    schema["required"].remove("open_frontier_fine_indices")

    # Constrain citations to IDs present in this window.
    direct_refs = [ref for ref, item in zip(evidence_refs, items) if not item.is_derived]
    evidence_note_schema = event_schema["properties"]["evidence_note"]["items"]
    reference_fields = [
        (event_schema["properties"]["event_evidence_refs"], direct_refs),
        (event_schema["properties"]["context_evidence_refs"], list(context_by_ref)),
        (evidence_note_schema["properties"]["evidence_refs"], direct_refs),
        (evidence_note_schema["properties"]["context_evidence_refs"], list(context_by_ref)),
    ]
    if not direct_refs:
        event_schema["properties"]["evidence_note"]["maxItems"] = 0
    for field_schema, allowed_refs in reference_fields:
        if allowed_refs:
            field_schema["items"]["enum"] = allowed_refs
        else:
            field_schema["maxItems"] = 0

    continuation_schema = schema["properties"]["fine_events"]["items"]["properties"][
        "continued_from_frontier_indices"
    ]
    prior_count = len(prior_frontier)
    if prior_count:
        continuation_schema["items"]["maximum"] = prior_count - 1
    else:
        continuation_schema["maxItems"] = 0
        event_schema["properties"]["summary"]["type"] = "string"

    continuation_refs_schema = schema["properties"]["fine_events"]["items"]["properties"][
        "continuation_evidence_refs"
    ]
    if prior_count and head_evidence_refs:
        continuation_refs_schema["items"]["enum"] = head_evidence_refs
    else:
        continuation_refs_schema["maxItems"] = 0

    fine_images, timeline_parts = _build_window_model_inputs(config, payload, items)

    validation_feedback: dict[str, Any] | None = None
    fine_result: dict[str, Any] = {}
    internal_fine: list[dict[str, Any]] = []
    fine_reported_open_indices: list[int] = []
    duration_closed_indices: set[int] = set()

    for fine_attempt in range(1, 4):
        attempt_validation_feedback: dict[str, Any] | None = None
        try:
            if timeline_parts is None:
                attempt_payload = dict(payload)
                if validation_feedback is not None:
                    attempt_payload["validation_feedback"] = validation_feedback
                input_text = json.dumps(attempt_payload, ensure_ascii=False, separators=(",", ":"))
                media_kwargs: dict[str, Any] = {"images": fine_images}
            else:
                retry_parts = timeline_parts + (
                    [
                        "\nVALIDATION FEEDBACK\n"
                        + json.dumps(validation_feedback, ensure_ascii=False)
                    ]
                    if validation_feedback
                    else []
                )
                input_text = "".join(part for part in retry_parts if isinstance(part, str))
                media_kwargs = {"content_parts": retry_parts}
            if (validation_feedback or {}).get(
                "error_code"
            ) == "retained_summary_after_rejected_continuation":
                fine_result = _repair_continuation_fields(
                    config,
                    generator,
                    schema,
                    fine_result,
                    validation_feedback,
                    input_text,
                    media_kwargs,
                )
            else:
                fine_result = generator.generate_json(
                    stage="fine_events",
                    model=config.model,
                    instructions=config.event_instructions or EGOLIFE_MEMORY_PROMPT,
                    input_text=input_text,
                    schema_name="long_video_fine_events",
                    schema=schema,
                    image_detail=config.image_detail,
                    **media_kwargs,
                )
            raw_fine = fine_result.get("fine_events")
            if not isinstance(raw_fine, list):
                raise ValueError("unified Event model returned invalid fine Events")
            if "open_frontier_fine_indices" not in fine_result:
                if any(not isinstance(row.get("is_open"), bool) for row in raw_fine):
                    raise ValueError("each fine Event must supply a boolean is_open")
                fine_result = {
                    **fine_result,
                    "open_frontier_fine_indices": [
                        index for index, row in enumerate(raw_fine) if row["is_open"]
                    ],
                    "fine_events": [
                        {key: value for key, value in row.items() if key != "is_open"}
                        for row in raw_fine
                    ],
                }
                raw_fine = fine_result["fine_events"]

            parsed_fine: list[dict[str, Any]] = []
            parsed_index_by_model_index: dict[int, int] = {}
            for fine_index, raw_row in enumerate(raw_fine):
                summary_retained = False
                if (
                    raw_row.get("summary") is None
                    and not raw_row.get("evidence_note")
                    and not raw_row.get("event_evidence_refs")
                    and not raw_row.get("continuation_evidence_refs")
                ):
                    continue
                if isinstance(raw_row, dict) and raw_row["summary"] is None:
                    indices = raw_row.get("continued_from_frontier_indices", [])
                    if not isinstance(indices, list) or len(indices) != 1:
                        raise ValueError(
                            "summary=null requires exactly one prior Event; new Events need a summary"
                        )
                    prior_index = int(indices[0])
                    if prior_index < 0 or prior_index >= len(prior_frontier):
                        raise ValueError("summary=null references an unknown prior Event")
                    raw_row = {**raw_row, "summary": prior_frontier[prior_index]["text"]}
                    summary_retained = True
                raw_row = {**raw_row, "text": raw_row["summary"]}
                row = normalize_event_record(raw_row, identity=config.wearer_identity)
                try:
                    continuation_indices = list(
                        dict.fromkeys(
                            int(index) for index in row.get("continued_from_frontier_indices", [])
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "continued_from_frontier_indices must contain integers"
                    ) from exc
                raw_continuation_refs = row.get("continuation_evidence_refs", [])
                continuation_refs = (
                    list(dict.fromkeys(str(ref) for ref in raw_continuation_refs))
                    if isinstance(raw_continuation_refs, list)
                    else []
                )
                if len(continuation_indices) > 1:
                    attempt_validation_feedback = {
                        "error_code": "multiple_prior_frontier_continuations",
                        "fine_event_temp_id": f"F{fine_index:04d}",
                        "continued_from_frontier_indices": continuation_indices,
                        "required_correction": (
                            "A Fine Event may continue at most one prior frontier Event. "
                            "Keep converging prior strands separate or start a new Event."
                        ),
                    }
                    raise ValueError(
                        "a current fine Event may continue at most one prior frontier row"
                    )
                if any(index < 0 or index >= len(prior_frontier) for index in continuation_indices):
                    raise ValueError("fine Event continuation index is outside prior_open_frontier")
                notes: list[dict[str, Any]] = []
                skipped_boundary_evidence_note = 0
                for evidence_note in row.get("evidence_note", []):
                    evidence_note_text = str(evidence_note["text"]).strip()
                    if not evidence_note_text:
                        raise ValueError(
                            "unified construction evidence_note text must be non-empty"
                        )
                    if "evidence_refs" in evidence_note:
                        refs = list(
                            dict.fromkeys(str(ref) for ref in evidence_note["evidence_refs"])
                        )
                        unknown_refs = [ref for ref in refs if ref not in evidence_index_by_ref]
                        if unknown_refs:
                            raise ValueError(
                                "evidence_note evidence ref is outside evidence items: "
                                f"{unknown_refs[:3]}"
                            )
                        indices = sorted({evidence_index_by_ref[ref] for ref in refs})
                    else:
                        indices = sorted(
                            {int(index) for index in evidence_note["evidence_indices"]}
                        )
                    if not indices or any(index < 0 or index >= len(items) for index in indices):
                        raise ValueError("evidence_note evidence index is outside evidence items")
                    if any(items[index].is_derived for index in indices):
                        raise ValueError(
                            "construction evidence_note may cite direct evidence items only; "
                            "derived hints are not independent support"
                        )
                    boundary_refs = [
                        evidence_refs[index] for index in indices if not is_fresh_item(items[index])
                    ]
                    fresh_indices = [index for index in indices if is_fresh_item(items[index])]
                    if boundary_refs and not fresh_indices:
                        # Overlap-only claims belong to the previous window.
                        skipped_boundary_evidence_note += 1
                        continue
                    if boundary_refs:
                        indices = fresh_indices
                    evidence_note_context_ids = list(
                        dict.fromkeys(
                            [
                                *resolve_context_refs(
                                    evidence_note.get("context_evidence_refs", []),
                                    max(items[index].end_time for index in indices),
                                ),
                                *(
                                    items[evidence_index_by_ref[ref]].id
                                    for ref in boundary_refs
                                    if items[evidence_index_by_ref[ref]].id in context_ref_by_id
                                ),
                            ]
                        )
                    )
                    notes.append(
                        {
                            "text": evidence_note_text,
                            "context_evidence_ids": evidence_note_context_ids,
                            "evidence_indices": indices,
                            "evidence_item_ids": [items[index].id for index in indices],
                            "supporting_evidence_ids": [items[index].id for index in indices],
                        }
                    )
                event_refs = list(
                    dict.fromkeys(str(ref) for ref in row.get("event_evidence_refs", []))
                )
                unknown_event_refs = [ref for ref in event_refs if ref not in evidence_index_by_ref]
                if unknown_event_refs:
                    raise ValueError(
                        f"Event evidence ref is outside evidence items: {unknown_event_refs[:3]}"
                    )
                event_ref_indices = sorted({evidence_index_by_ref[ref] for ref in event_refs})
                if any(items[index].is_derived for index in event_ref_indices):
                    raise ValueError("Event evidence refs must cite direct evidence")
                boundary_event_indices = [
                    index for index in event_ref_indices if not is_fresh_item(items[index])
                ]
                event_ref_indices = [
                    index for index in event_ref_indices if is_fresh_item(items[index])
                ]
                if not notes and not event_ref_indices and summary_retained:
                    # New boundary observations can support continuity without adding claims.
                    event_ref_indices = sorted(
                        {
                            evidence_index_by_ref[ref]
                            for ref in continuation_refs
                            if ref in evidence_index_by_ref
                            and not items[evidence_index_by_ref[ref]].is_derived
                            and is_head_continuity_item(items[evidence_index_by_ref[ref]])
                            and is_fresh_item(items[evidence_index_by_ref[ref]])
                        }
                    )
                    if not event_ref_indices:
                        continue
                if not notes and not event_ref_indices:
                    if boundary_event_indices or skipped_boundary_evidence_note:
                        continue
                    raise ValueError(
                        "Event without indexed evidence_note needs fresh event_evidence_refs"
                    )
                evidence_indices = sorted(
                    {
                        index
                        for evidence_note in notes
                        for index in evidence_note["evidence_indices"]
                    }
                    | set(event_ref_indices)
                )
                event_context_ids = list(
                    dict.fromkeys(
                        [
                            *resolve_context_refs(
                                row.get("context_evidence_refs", []),
                                max(items[index].end_time for index in evidence_indices),
                            ),
                            *(
                                items[index].id
                                for index in boundary_event_indices
                                if items[index].id in context_ref_by_id
                            ),
                        ]
                    )
                )
                event_text = str(row["text"]).strip()
                if not event_text:
                    raise ValueError("unified fine Event text must be non-empty")
                if (
                    is_placeholder_event_text(event_text)
                    or is_time_only_event_text(event_text)
                    or (notes and all(is_placeholder_event_text(note["text"]) for note in notes))
                ):
                    raise ValueError(
                        "synthetic placeholder Fine Event; omit it or replace it with grounded evidence"
                    )
                evidence_note_people = _roster_mentions(
                    "\n".join(note["text"] for note in notes), config
                )
                parsed_index_by_model_index[fine_index] = len(parsed_fine)
                parsed_fine.append(
                    {
                        "temp_id": f"F{fine_index:04d}",
                        "start_index": evidence_indices[0],
                        "end_index": evidence_indices[-1],
                        "evidence_indices": evidence_indices,
                        "evidence_item_ids": [items[index].id for index in evidence_indices],
                        "context_evidence_ids": list(
                            dict.fromkeys(
                                [
                                    *event_context_ids,
                                    *(
                                        ref
                                        for note in notes
                                        for ref in note["context_evidence_ids"]
                                    ),
                                ]
                            )
                        ),
                        "evidence_note": notes,
                        "text": event_text,
                        "people": list(
                            dict.fromkeys([*row.get("people", []), *evidence_note_people])
                        ),
                        "status": "EVENT",
                        "continued_from_frontier_indices": continuation_indices,
                        "continuation_evidence_refs": continuation_refs,
                        "continuation_rejected": False,
                        "summary_retained": summary_retained,
                    }
                )

            for row in parsed_fine:
                continuation_indices = row["continued_from_frontier_indices"]
                if not continuation_indices:
                    if row["continuation_evidence_refs"]:
                        row["continuation_evidence_refs"] = []
                    continue
                valid_refs = [
                    ref
                    for ref in row["continuation_evidence_refs"]
                    if ref in evidence_index_by_ref
                    and not items[evidence_index_by_ref[ref]].is_derived
                    and is_head_continuity_item(items[evidence_index_by_ref[ref]])
                ]
                if not valid_refs:
                    row["continued_from_frontier_indices"] = []
                    row["continuation_evidence_refs"] = []
                    row["continuation_rejected"] = True
                    continue
                row["continuation_evidence_refs"] = valid_refs

            # Resolve competing continuations only after removing unsupported claims.
            continuation_claims: dict[int, list[dict[str, Any]]] = {}
            for row in parsed_fine:
                for prior_index in row["continued_from_frontier_indices"]:
                    continuation_claims.setdefault(prior_index, []).append(row)

            for prior_index, candidates in continuation_claims.items():
                if len(candidates) < 2:
                    continue
                prior_end = _frontier_time(config, prior_frontier[prior_index].get("end_time"))

                def continuation_score(row: dict[str, Any]) -> tuple[float, int]:
                    return (
                        abs(
                            seconds_between(
                                parse_axis_time(boundary_values(row)[0], config.time_axis),
                                prior_end,
                            )
                        ),
                        -len(row["continuation_evidence_refs"]),
                    )

                ranked = sorted(candidates, key=continuation_score)
                # Leave ambiguous continuations unmerged.
                winner = (
                    ranked[0]
                    if continuation_score(ranked[0]) != continuation_score(ranked[1])
                    else None
                )
                for row in candidates:
                    if row is winner:
                        continue
                    row["continued_from_frontier_indices"] = []
                    row["continuation_evidence_refs"] = []
                    row["continuation_rejected"] = True

            rejected_summary_indices = [
                int(row["temp_id"][1:])
                for row in parsed_fine
                if row["summary_retained"] and not row["continued_from_frontier_indices"]
            ]
            if rejected_summary_indices:
                attempt_validation_feedback = {
                    "error_code": "retained_summary_after_rejected_continuation",
                    "repair_event_indices": rejected_summary_indices,
                    "required_correction": "Supply valid continuity references or a summary for a separate current Event; keep Evidence notes unchanged.",
                }
                raise ValueError(
                    "summary=null cannot retain a summary after its continuation was rejected; "
                    "supply valid continuity refs or give the separate new Event its own summary"
                )

            raw_open_indices = list(
                dict.fromkeys(
                    int(index) for index in fine_result.get("open_frontier_fine_indices", [])
                )
            )
            fine_reported_open_indices = [
                parsed_index_by_model_index[index]
                for index in raw_open_indices
                if index in parsed_index_by_model_index
            ]
            attempt_duration_closed_indices: set[int] = set()
            if not window.is_final_window:
                invalid_indices = [
                    index for index in raw_open_indices if index < 0 or index >= len(raw_fine)
                ]
                if invalid_indices:
                    attempt_validation_feedback = {
                        "error_code": "frontier_index_out_of_range",
                        "fine_event_count": len(raw_fine),
                        "reported_open_frontier_fine_indices": raw_open_indices,
                        "required_correction": (
                            "Every open frontier index must reference an existing Fine Event."
                        ),
                    }
                    raise ValueError("unified frontier index is outside fine Events")

                # Apply the duration limit after accepting the full continuation.
                for index in fine_reported_open_indices:
                    row = parsed_fine[index]
                    start, end = boundary_values(row)
                    spans = [
                        (
                            parse_axis_time(start, config.time_axis),
                            parse_axis_time(end, config.time_axis),
                        ),
                        *(
                            (
                                _frontier_time(config, prior_frontier[i].get("start_time")),
                                _frontier_time(config, prior_frontier[i].get("end_time")),
                            )
                            for i in row["continued_from_frontier_indices"]
                        ),
                    ]
                    duration = seconds_between(
                        max(end for _, end in spans), min(start for start, _ in spans)
                    )
                    if duration >= config.event_continuation_max_seconds:
                        attempt_duration_closed_indices.add(index)

                outside_tail = [
                    {
                        "fine_event_index": index,
                        "actual_end_index": parsed_fine[index]["end_index"],
                    }
                    for index in fine_reported_open_indices
                    if index not in attempt_duration_closed_indices
                    and not _event_reaches_frontier_tail(config, window, items, parsed_fine[index])
                ]
                if outside_tail:
                    attempt_validation_feedback = {
                        "error_code": "frontier_outside_right_tail",
                        "boundary_seconds": _event_boundary_seconds(config),
                        "invalid_open_frontier_events": outside_tail,
                        "required_correction": (
                            "An open Event must still be active at the right boundary, with "
                            "a raw tail anchor or direct tail support."
                        ),
                    }
                    raise ValueError(
                        "open frontier Event lacks direct support near the right boundary"
                    )

            internal_fine = parsed_fine
            duration_closed_indices = attempt_duration_closed_indices
            break
        except (KeyError, TypeError, ValueError) as exc:
            if fine_attempt == 3:
                raise ValueError(
                    f"Fine Event output remained semantically invalid after 3 attempts: {exc}"
                ) from exc
            validation_feedback = {
                "previous_attempt": fine_attempt,
                "error": str(exc),
                **(
                    attempt_validation_feedback
                    or {
                        "error_code": "fine_event_semantic_contract_violation",
                        "required_correction": (
                            "Return a complete schema-valid replacement fixing the stated "
                            "semantic/index error."
                        ),
                    }
                ),
            }

    open_indices = (
        []
        if window.is_final_window
        else [index for index in fine_reported_open_indices if index not in duration_closed_indices]
    )
    published_open_indices = set(open_indices)

    finalized = [
        row
        for index, row in enumerate(internal_fine)
        if row["status"] == "EVENT" and index not in published_open_indices
    ]
    finalized.sort(key=lambda row: (row["start_index"], row["end_index"], row["temp_id"]))
    continued_prior_indices = {
        prior_index
        for row in internal_fine
        for prior_index in row["continued_from_frontier_indices"]
    }
    closed_prior_events = [
        _closed_frontier_event(config, dict(prior), prior_index)
        for prior_index, prior in enumerate(all_prior_frontier)
        if prior_index not in continued_prior_indices
    ]

    fine_events: list[dict[str, Any]] = []
    for row in finalized:
        start_bound, end_bound = boundary_values(row)
        current_start = parse_axis_time(start_bound, config.time_axis)
        current_end = parse_axis_time(end_bound, config.time_axis)
        continued_rows = [
            dict(prior_frontier[index]) for index in row["continued_from_frontier_indices"]
        ]
        prior_times = [
            (
                _frontier_time(config, prior.get("start_time")),
                _frontier_time(config, prior.get("end_time")),
            )
            for prior in continued_rows
        ]
        merged_start = min([current_start, *(start for start, _ in prior_times)])
        merged_end = max([current_end, *(end for _, end in prior_times)])
        start_value, end_value, raw_ptr = _frontier_raw_range(config, merged_start, merged_end)
        merged_people = [
            *row["people"],
            *(person for prior in continued_rows for person in prior.get("people", [])),
        ]
        merged_evidence_note = _merge_evidence_note(
            *[list(prior.get("evidence_note", []) or []) for prior in continued_rows],
            list(row.get("evidence_note", []) or []),
        )
        event_text = row["text"]
        event_id = stable_id("EVT", config.scope_id, start_value, end_value, event_text)
        event = {
            "id": event_id,
            "text": event_text,
            "start_time": start_value,
            "end_time": end_value,
            "available_at": end_value,
            "raw_ptr": raw_ptr,
            "people": sorted({_canonical_person(str(person), config) for person in merged_people}),
            "_construction_evidence_note": merged_evidence_note,
            "_construction_direct_ids": list(
                dict.fromkeys(
                    [
                        *(
                            item_id
                            for prior in continued_rows
                            for item_id in prior.get("evidence_item_ids", [])
                        ),
                        *row["evidence_item_ids"],
                    ]
                )
            ),
            "_construction_context_ids": list(
                dict.fromkeys(
                    [
                        *(
                            item_id
                            for prior in continued_rows
                            for item_id in prior.get("context_evidence_ids", [])
                        ),
                        *row["context_evidence_ids"],
                    ]
                )
            ),
        }
        fine_events.append(event)

    frontier: list[dict[str, Any]] = []
    for index in open_indices:
        row = internal_fine[index]
        continued_rows = [
            dict(prior_frontier[prior_index])
            for prior_index in row["continued_from_frontier_indices"]
        ]
        start_bound, end_bound = boundary_values(row)
        current_start = parse_axis_time(start_bound, config.time_axis)
        current_end = parse_axis_time(end_bound, config.time_axis)
        prior_starts = [_frontier_time(config, prior.get("start_time")) for prior in continued_rows]
        prior_ends = [_frontier_time(config, prior.get("end_time")) for prior in continued_rows]
        frontier_start = min([current_start, *prior_starts])
        frontier_end = max([current_end, *prior_ends])
        frontier.append(
            {
                "temp_id": row["temp_id"],
                "start_time": format_axis_time(frontier_start, config.time_axis, config.timezone),
                "end_time": format_axis_time(frontier_end, config.time_axis, config.timezone),
                "text": row["text"],
                "people": list(
                    dict.fromkeys(
                        [
                            *row["people"],
                            *(
                                person
                                for prior in continued_rows
                                for person in prior.get("people", [])
                            ),
                        ]
                    )
                ),
                "evidence_note": _merge_evidence_note(
                    *[list(prior.get("evidence_note", []) or []) for prior in continued_rows],
                    list(row.get("evidence_note", []) or []),
                ),
                "evidence_item_ids": list(
                    dict.fromkeys(
                        [
                            *(
                                item_id
                                for prior in continued_rows
                                for item_id in prior.get("evidence_item_ids", [])
                            ),
                            *row["evidence_item_ids"],
                        ]
                    )
                ),
                "context_evidence_ids": list(
                    dict.fromkeys(
                        [
                            *(
                                item_id
                                for prior in continued_rows
                                for item_id in prior.get("context_evidence_ids", [])
                            ),
                            *row["context_evidence_ids"],
                        ]
                    )
                ),
                "continued_from_frontier_indices": row["continued_from_frontier_indices"],
            }
        )

    events = [*closed_prior_events, *fine_events]
    published_event_evidence_note = {
        event["id"]: event.pop("_construction_evidence_note", []) for event in events
    }
    published_event_evidence = {
        event["id"]: {
            "direct_evidence_ids": event.pop("_construction_direct_ids", []),
            "context_evidence_ids": event.pop("_construction_context_ids", []),
        }
        for event in events
    }
    debug_payload = {
        "evidence_items": [
            {
                **item.prompt_record(index=index),
                "ref": evidence_refs[index],
                "window_region": "fresh" if is_fresh_item(item) else "boundary_context",
            }
            for index, item in enumerate(items)
        ],
        "dialogue_context_items": [
            {**item.prompt_record(index=index), "ref": ref, "window_region": "dialogue_context"}
            for index, (ref, item) in enumerate(context_by_ref.items())
        ],
        "published_event_evidence": published_event_evidence,
        "published_event_evidence_note": published_event_evidence_note,
    }
    debug_payload = normalize_event_stage_data(
        {"debug": debug_payload}, identity=config.wearer_identity
    )["debug"]
    return events, frontier, debug_payload
