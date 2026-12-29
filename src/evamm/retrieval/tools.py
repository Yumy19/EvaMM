"""Retrieval tool schemas, call specs, argument normalization, and validation."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from evamm.common.utils import parse_timestamp

from . import evidence_set
from .config import (
    BRANCH_SCORE_POLICY,
    MAX_SEARCH_NODES,
    VIDEO_NODE_TIME_RANGE_DESC,
    is_video_presentation,
)

# Retrieval call specification and time-range validation


@dataclass(frozen=True)
class RetrievalCall:
    step_id: str
    op: str
    args: dict[str, Any]
    refs: tuple[str, ...]
    source: str


def validate_time_range(value: Any, *, timezone: str | None = None) -> str:
    if not isinstance(value, str):
        raise ValueError("time_range must be a quoted string")

    value = value.strip()
    if re.search(r"\bDAY", value, re.IGNORECASE):
        tokens = re.findall(
            r"\bDAY[1-9]\d*|(?<!\d)\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?",
            value,
            re.IGNORECASE,
        )
        if len(tokens) != 4 or any(
            not re.fullmatch(r"DAY[1-9]\d*", tokens[i], re.IGNORECASE) for i in (0, 2)
        ):
            raise ValueError("time_range requires two DAY and HH:MM:SS endpoint pairs")
        parts = [tokens[i].upper() + "T" + tokens[i + 1] for i in (0, 2)]
    else:
        parts = [part.strip() for part in value.split("/")]
    if len(parts) != 2:
        endpoint = (
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
            r"(?:Z|[+-]\d{2}:\d{2})?"
        )
        repaired = re.fullmatch(
            rf"(?P<start>{endpoint})(?:\s*[-→–]\s*|\s+)(?P<end>{endpoint})",
            value,
            re.IGNORECASE,
        )
        if repaired is None:
            raise ValueError("time_range must be START/END")
        parts = [repaired.group("start"), repaired.group("end")]

    if all(re.fullmatch(r"\d{2,}:\d{2}:\d{2}(?:\.\d+)?", part) for part in parts):

        def seconds(clock):
            hours, minutes, secs = map(float, clock.split(":"))
            if minutes >= 60 or secs >= 60:
                raise ValueError("Invalid video-relative HH:MM:SS endpoint")
            return str(hours * 3600 + minutes * 60 + secs)

        parts = [seconds(part) for part in parts]

    if timezone is not None:
        parts = [
            part + timezone
            if re.fullmatch(r"DAY[1-9]\d*T\d{2}:\d{2}:\d{2}(?:\.\d+)?", part, re.I)
            else part
            for part in parts
        ]

    numeric: list[float | None] = []
    temporal: list[datetime | float | None] = []
    axes: list[str | None] = []
    for part in parts:
        try:
            number = float(part)
        except ValueError:
            number = None
        if number is not None:
            if not math.isfinite(number) or number < 0:
                raise ValueError("video-relative time endpoints must be finite and non-negative")
            numeric.append(number)
            temporal.append(None)
            axes.append("video_relative")
            continue
        try:
            parsed = parse_timestamp(part)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid time_range endpoint {part!r}") from exc
        numeric.append(None)
        temporal.append(parsed)
        axes.append("day_relative" if re.fullmatch(r"DAY[1-9]\d*T.+", part, re.I) else "real_world")

    if axes[0] != axes[1]:
        raise ValueError("time_range endpoints must use one time axis")

    if axes[0] == "video_relative":
        if numeric[0] >= numeric[1]:
            raise ValueError("time_range start must be earlier than end")
    elif temporal[0] >= temporal[1]:
        raise ValueError("time_range start must be earlier than end")
    return f"{parts[0]}/{parts[1]}"


# Search argument normalization


def normalize_reference(value):
    if isinstance(value, list):
        return [normalize_reference(item) for item in value]
    if not isinstance(value, str):
        return value
    match = re.fullmatch(r"\s*(Event|Node|E)[\W_]*([0-9]+)[\W_]*", value, re.IGNORECASE)
    prefixes = {"event": "Event", "e": "Event", "node": "Node"}
    return prefixes[re.sub(r"[\W_]", "", match[1]).lower()] + str(int(match[2])) if match else value


def _load_nodes_json(text):
    while True:
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            # Repair an escaped string delimiter only where JSON expects a value.
            # Escapes inside valid query strings are never rewritten.
            match = re.match(r'\\"((?:[^"\\]|\\.)*?)\\"(?=\s*[,}\]])', text[exc.pos :])
            if exc.msg != "Expecting value" or match is None:
                raise
            replacement = json.dumps(json.loads('"' + match[1] + '"'), ensure_ascii=False)
            text = text[: exc.pos] + replacement + text[exc.pos + match.end() :]


def decode_nodes(value):
    if not isinstance(value, str):
        return value
    try:
        decoded = _load_nodes_json(value)
        if isinstance(decoded, str):
            return decode_nodes(decoded)
        if isinstance(decoded, dict) and set(decoded) == {"nodes"}:
            return decoded["nodes"]
        return [decoded] if isinstance(decoded, dict) else decoded
    except json.JSONDecodeError:
        pass
    # Recover complete object sequences with missing array brackets, never partial objects.
    text = value.strip()
    if not text.startswith(("[", "{")):
        raise ValueError("nodes must be a JSON array")
    bracketed = text.startswith("[")
    decoder, nodes, pos = json.JSONDecoder(), [], int(bracketed)
    while True:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        item, pos = decoder.raw_decode(text, pos)
        if not isinstance(item, dict):
            raise ValueError("each node must be an object")
        nodes.append(item)
        remainder = text[pos:].strip()
        if not remainder or bracketed and remainder == "]":
            return nodes
        if not remainder.startswith(","):
            raise ValueError("nodes contains invalid trailing content")
        pos = text.index(",", pos) + 1


def normalize_arguments(params):
    params = deepcopy(params)
    params["nodes"] = decode_nodes(params["nodes"])
    notices = []
    if isinstance(params["nodes"], dict):
        params["nodes"] = [params["nodes"]]
    if isinstance(params["nodes"], list):
        shared_range = params.pop("time_range", None)
        for i, node in enumerate(params["nodes"], 1):
            if isinstance(node, dict):
                if shared_range is not None:
                    if "time_range" in node and node["time_range"] != shared_range:
                        raise ValueError("conflicting shared and node time_range")
                    node["time_range"] = shared_range
                node["id"] = f"n{i}"
                node.setdefault("type", "event")
                if isinstance(node["type"], str):
                    node["type"] = node["type"].strip().lower()
                if node["type"] == "visual" and "keywords" in node:
                    node.pop("keywords")
                    notices.append(
                        "Visual keywords were ignored; keywords apply only to Event nodes."
                    )
                for key in {"before", "after", "around", "during"} & node.keys():
                    node[key] = normalize_reference(node[key])
    return params, notices


# Tool JSON schemas

RELATIONS = ("before", "after", "around", "during")


def search_tool():
    event_ref = {"type": "string", "pattern": "^(Event[1-9][0-9]*|Frame[1-9][0-9]*)$"}
    single_ref = {"type": "string", "pattern": "^(Event[1-9][0-9]*|Frame[1-9][0-9]*|Node[12])$"}
    reference = {"anyOf": [single_ref, {"type": "array", "items": event_ref, "minItems": 1}]}
    common = {
        "type": {"type": "string", "enum": ["event", "visual"]},
        "query": {"type": "string", "minLength": 1},
        "time_range": {
            "type": "string",
            "description": VIDEO_NODE_TIME_RANGE_DESC
            if is_video_presentation()
            else 'START/END using full DAY timestamps, e.g. "DAY4T00:00:00/DAY4T23:59:59".',
        },
        "people": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Filter by confirmed participants only.",
        },
        "keywords": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Query terms for lexical matching.",
        },
        **{key: deepcopy(reference) for key in RELATIONS},
    }
    meanings = {
        "before": "This node precedes the reference Event.",
        "after": "This node follows the reference Event.",
        "around": "Search near the reference Event using the configured temporal window.",
        "during": "Inspect frames within each reference Event's actual source-time interval.",
    }
    for key, meaning in meanings.items():
        if key in common:
            common[key]["description"] = meaning
    common["type"].update(
        default="event",
        description="Event retrieves actions, interactions and speech. Visual retrieves still frames; at most one per call.",
    )
    common["query"]["description"] = (
        "For visual, use a short description rather than a question. Describe only the target and the detail visible in one frame: appearance, position or contents. Focus on the needed view; omit names, unconfirmed locations, guesses and answer choices."
    )
    common["people"]["description"] = (
        "Filter Events where all listed people appear in the Event or its immediately previous/next Events on the same day within a five-minute gap (logical AND). Use only confirmed participants, not guesses or answer choices."
    )
    common["keywords"]["description"] = "Event only: query terms for lexical matching."
    common["before"]["description"] += " Visual includes the reference interval and earlier frames."
    common["after"]["description"] += (
        " Visual includes the reference interval and later frames up to current time."
    )
    common["during"]["description"] = (
        "Visual only: frames within the reference Event’s video-time interval."
    )
    return {
        "type": "function",
        "function": {
            "name": "search",
            "description": 'Search Event or Visual nodes. Relations accept existing Event or Frame labels (one or a list) or an earlier Event node in this call (Node1 or Node2, e.g., before="Node1"), representing its candidate Events without selecting one first. Independent searches share 20 deduplicated path slots.',
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "nodes": {
                        "type": "array",
                        "description": "Array of node objects, even for one node.",
                        "minItems": 1,
                        "maxItems": MAX_SEARCH_NODES,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": common,
                            "required": ["query"],
                        },
                    }
                },
                "required": ["nodes"],
            },
        },
    }


_EVENT_REF_SCHEMA: dict[str, Any] = {
    "anyOf": [
        {"type": "string", "pattern": "^Event[1-9][0-9]*$"},
        {
            "type": "array",
            "items": {"type": "string", "pattern": "^Event[1-9][0-9]*$"},
            "minItems": 1,
            "uniqueItems": True,
        },
    ]
}

# Parameter schemas for individual search nodes.
RETRIEVAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "event",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "before": deepcopy(_EVENT_REF_SCHEMA),
                    "after": deepcopy(_EVENT_REF_SCHEMA),
                    "around": deepcopy(_EVENT_REF_SCHEMA),
                    "time_range": {"type": "string"},
                    "people": {"type": "array", "items": {"type": "string"}},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "visual",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "people": {"type": "array", "items": {"type": "string"}},
                    "during": deepcopy(_EVENT_REF_SCHEMA),
                    "before": deepcopy(_EVENT_REF_SCHEMA),
                    "after": deepcopy(_EVENT_REF_SCHEMA),
                    "around": deepcopy(_EVENT_REF_SCHEMA),
                    "time_range": {"type": "string"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]

FINAL_ANSWER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "final_answer",
        "description": (
            "Submit the best-supported answer and end this question. "
            "This is not a retrieval operation."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["choice"],
            "properties": {
                "choice": {"type": "string", "enum": ["A", "B", "C", "D"]},
            },
        },
    },
}


def available_tools(
    *,
    include_final: bool = False,
) -> list[dict[str, Any]]:
    """Return the active search tool and, after the first round, final_answer."""

    tools = [search_tool()]
    if include_final:
        tools.append(deepcopy(FINAL_ANSWER_TOOL))
    return tools


# Event subset selection and argument validation


PARAMETERS = {tool["function"]["name"]: tool["function"]["parameters"] for tool in RETRIEVAL_TOOLS}


def select_evidence(executor, ledger, labels, source_id, *, argument):
    if isinstance(labels, str):
        labels = [labels]
    if not isinstance(labels, list) or not labels or any(not isinstance(x, str) for x in labels):
        raise ValueError(f"{argument} requires a nonempty list of known Event labels")
    labels = list(dict.fromkeys(labels))
    events = {label: eid for eid, label in ledger.labels.items()}
    groups, audit = [], []
    for label in labels:
        if label in events:
            eid = events[label]
            data = executor.get_event_evidence(eid)
            if data is None:
                raise ValueError(f"{label} is no longer available")
            event = {**data["event"], "evidence_note": data["evidence_note"]}
            group = evidence_set.make_group(
                f"{source_id}.{len(groups)}", events=[event], source_steps=[source_id]
            )
            audit.append({"label": label, "kind": "event", "source_id": eid})
        else:
            raise ValueError(f"Unknown Event label {label!r}; select known Event labels only")
        group["_branch_state"] = {
            "bindings": {source_id: eid},
            "step_scores": {},
            "score": 0.0,
            "matched_steps": 0,
            "score_policy": BRANCH_SCORE_POLICY,
        }
        groups.append(group)
    return evidence_set.rebuild(groups), audit


def validate_arguments(name, params):
    if name not in PARAMETERS or not isinstance(params, dict):
        raise ValueError("Unknown tool or invalid argument object")
    schema = PARAMETERS[name]
    extra = set(params) - set(schema["properties"])
    missing = set(schema["required"]) - set(params)
    if extra or missing:
        raise ValueError(
            f"Invalid {name} arguments: unknown={sorted(extra)}, missing={sorted(missing)}"
        )
