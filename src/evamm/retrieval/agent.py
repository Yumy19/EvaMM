"""Multi-round relational retrieval agent and per-question inference runtime."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from evamm.common.llm import post_json
from evamm.common.prompts import EGOLIFE_SEARCH_PROMPT, VIDEOMME_SEARCH_PROMPT
from evamm.common.utils import (
    egolife_timestamp,
    parse_timestamp,
    write_json,
)

from .config import (
    FRAME_MAX_SIDES,
    MAX_INPUT_IMAGES,
    MAX_SEARCH_NODES,
    RETRIEVAL_OPTIONS,
    format_video_time,
    is_video_presentation,
)
from .evidence import (
    attach_evidence_note_routes,
    evidence_note_recent_document,
)
from .frames import prepare_frame_blocks
from .ledger import AgentEvidenceLedger
from .presentation import (
    format_time,
    group_visual_content,
    make_answerer_text,
    prepare_visual_view,
)
from .search import execute_search, parse_search
from .tools import FINAL_ANSWER_TOOL, available_tools
from .vectors import FrameVectorMemoryExecutor

MAX_ROUNDS = 3


def system_prompt() -> str:
    template = VIDEOMME_SEARCH_PROMPT if is_video_presentation() else EGOLIFE_SEARCH_PROMPT
    return template.format(max_rounds=MAX_ROUNDS)


def system_prompt_sha256() -> str:
    return hashlib.sha256(system_prompt().encode()).hexdigest()


# Per-question runtime, answerer prompt construction, and choice scoring


class EvaluationError(RuntimeError):
    """Raised for a recoverable per-question or answerer failure."""


def _effective_memory_bounds(
    scope: Mapping[str, Any], reference_time: str
) -> tuple[str | None, str | None]:
    # Expose only the horizon actually available at the question time.
    cutoff = parse_timestamp(reference_time)
    visible: list[tuple[float, float, str, str]] = []
    for item in scope.get("covered_ranges") or ():
        if not isinstance(item, Mapping):
            continue
        try:
            start_text = str(item["start_time"])
            end_text = str(item["end_time"])
            start = parse_timestamp(start_text)
            end = parse_timestamp(end_text)
        except (KeyError, TypeError, ValueError):
            continue
        if start > cutoff or end < start:
            continue
        if start <= min(end, cutoff):
            visible.append((start, end, start_text, end_text))

    if not visible:
        return None, None
    visible.sort(key=lambda row: (row[0], row[1]))
    memory_start = visible[0][2]
    last_end = visible[-1][1]
    memory_end = reference_time if last_end > cutoff else visible[-1][3]
    return memory_start, memory_end


def _query_runtime(row: Mapping[str, Any], memory: Mapping[str, Any]) -> dict[str, Any]:
    scope = memory.get("scope")
    if not isinstance(scope, Mapping):
        raise EvaluationError("memory has no scope metadata")
    if scope.get("time_axis") == "video_relative":
        bounds = scope.get("covered_ranges", [])
        return {
            "reference_time": str(max(float(r["end_time"]) for r in bounds)),
            "time_axis": "video_relative",
            "timezone": "+00:00",
            "memory_scope": "complete_video",
            "memory_start": str(min(float(r["start_time"]) for r in bounds)),
            "memory_end": str(max(float(r["end_time"]) for r in bounds)),
        }
    query = row.get("query_time")
    if not isinstance(query, Mapping):
        raise EvaluationError("QA row has no query_time")
    timezone_text = str(scope.get("timezone") or "+00:00")
    reference_time = egolife_timestamp(query["date"], query["time"], timezone_text)
    memory_start, memory_end = _effective_memory_bounds(scope, reference_time)
    runtime = {
        "reference_time": reference_time,
        "time_axis": scope.get("time_axis"),
        "timezone": timezone_text,
        "memory_scope": "available_to_reference_time",
        "memory_start": memory_start,
        "memory_end": memory_end,
    }
    wearer_identity = memory.get("wearer_identity")
    if isinstance(wearer_identity, str) and wearer_identity.strip():
        runtime["wearer_identity"] = wearer_identity.strip()
    return runtime


def _assert_evidence_available_at(evidence_bundle: Mapping[str, Any], reference_time: str) -> None:
    """Reject any final evidence that was not available by the QA query time."""

    cutoff = parse_timestamp(reference_time)
    violations: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            item_id = str(value.get("id", "<unknown>"))
            if "available_at" in value:
                available_at = parse_timestamp(str(value["available_at"]))
                if available_at > cutoff:
                    violations.append(f"event {item_id} available_at={value['available_at']}")
            visual_rows = value.get("visual_occurrences")
            if isinstance(visual_rows, Sequence) and not isinstance(visual_rows, (str, bytes)):
                for occurrence in visual_rows:
                    if not isinstance(occurrence, Mapping):
                        continue
                    end_time = parse_timestamp(str(occurrence["end_time"]))
                    if end_time > cutoff:
                        violations.append(
                            f"visual {occurrence.get('id', '<unknown>')} "
                            f"end_time={occurrence['end_time']}"
                        )
            for nested in value.values():
                visit(nested)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for nested in value:
                visit(nested)

    visit(evidence_bundle)
    if violations:
        unique = list(dict.fromkeys(violations))
        raise EvaluationError(
            f"retrieval returned evidence after query_time {reference_time}: {'; '.join(unique)}"
        )


def _content_text_blocks(content: Sequence[Mapping[str, Any]]) -> str:
    """Return every textual block sent alongside multimodal content."""

    return "\n".join(
        str(item.get("text", ""))
        for item in content
        if isinstance(item, Mapping) and item.get("type") == "text"
    )


def _choices(row: Mapping[str, Any]) -> dict[str, str]:
    return {letter: str(row.get(f"choice_{letter.lower()}", "")) for letter in "ABCD"}


def _score_choice(
    choice: str | None,
    expected_choice: str,
    choices: Mapping[str, str],
) -> dict[str, Any]:
    valid_choices = choice is not None and choice in choices and expected_choice in choices
    letter_match = bool(valid_choices and choice == expected_choice)
    option_text = str(choices[choice]).strip() if valid_choices else ""
    expected_text = str(choices[expected_choice]).strip() if valid_choices else ""
    option_text_match = bool(expected_text and option_text == expected_text)
    return {
        "passed": letter_match or option_text_match,
        "choice": choice,
        "expected_choice": expected_choice,
        "letter_match": letter_match,
        "option_text_match": option_text_match,
    }


def query_input(
    runtime: Mapping[str, Any],
    row: Mapping[str, Any],
) -> str:
    if is_video_presentation():
        return (
            f"# Video context\n\nComplete video: 00:00:00–{format_video_time(runtime['memory_end'])} "
            f"(HH:MM:SS from video start). Tool time_range uses HH:MM:SS/HH:MM:SS.\n\n"
            f"# Question\n\n{row['question']}"
        )
    lines = ["# Runtime"]
    if runtime.get("reference_time") is not None:
        lines.append(f"- Current time: {format_time(runtime['reference_time'])}")
    if runtime.get("wearer_identity") is not None:
        lines.append(f"- Wearer: {runtime['wearer_identity']}")
    start, end = runtime.get("memory_start"), runtime.get("memory_end")
    if start is not None and end is not None:
        lines.append(f"- Available memory: {format_time(start)} → {format_time(end)}")
    lines.extend(["", "# Question", "", str(row["question"])])
    return "\n".join(lines)


def _safe_slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") or "model"


def _error_kind(exc: BaseException) -> str:
    """Keep the failure cause in the evaluation result."""

    diagnostics = getattr(exc, "diagnostics", None)
    if isinstance(diagnostics, Mapping) and diagnostics.get("error_kind"):
        diagnostic_kind = str(diagnostics["error_kind"])
        if diagnostic_kind in {"context_limit", "infrastructure_error"}:
            return diagnostic_kind
        return "evaluation_error"
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return "infrastructure_error"
    text = str(exc).lower()
    if "refine context limit" in text or "context length" in text:
        return "context_limit"
    transport_markers = (
        "api connection",
        "connection refused",
        "connection reset",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "http 408",
        "http 409",
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "worker proc",
        "engine dead",
    )
    return (
        "infrastructure_error"
        if any(marker in text for marker in transport_markers)
        else "evaluation_error"
    )


# Multi-round search and answer agent loop


def _sampling_options(model: str) -> dict:
    """Use the same Qwen thinking-mode sampling profile in every round."""
    if "qwen" not in model.casefold():
        return {}
    return {
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }


def _update_visual_frame_history(
    candidate_ledger: AgentEvidenceLedger,
    prev_call_count: int,
    visual_round: int,
    frame_history: dict[str, int],
    visible: dict,
) -> tuple[int, dict[str, int]]:
    """Assign Frame labels and visual-age resolutions across retrieval rounds."""
    current_visuals = {
        visual_id
        for call in candidate_ledger.calls[prev_call_count:]
        for visual_id in call["visuals"]
    }
    visible["visual_occurrences"].sort(key=lambda item: str(item["id"]) not in current_visuals)
    visible["_current_visual_ids"] = sorted(current_visuals)
    next_visual_round = visual_round
    next_frame_history = dict(frame_history)
    for visual_call in candidate_ledger.calls[prev_call_count:]:
        if not visual_call["visuals"]:
            continue
        next_visual_round += 1
        selected_pointers = set()
        visual_call["frame_labels"] = []
        for visual_id in visual_call["visuals"]:
            item = candidate_ledger.visuals[visual_id]
            pointer = str(item["raw_ptr"])
            if pointer in selected_pointers:
                continue
            if len(selected_pointers) >= MAX_INPUT_IMAGES:
                break
            selected_pointers.add(pointer)
            next_frame_history[pointer] = next_visual_round
            label = candidate_ledger.frame_labels.setdefault(
                pointer, f"Frame{len(candidate_ledger.frame_labels) + 1}"
            )
            visual_call["frame_labels"].append(label)
    visible["_frame_labels"] = dict(candidate_ledger.frame_labels)
    visible["_visual_frame_sizes"] = {
        pointer: FRAME_MAX_SIDES[next_visual_round - retrieved_round]
        for pointer, retrieved_round in next_frame_history.items()
        if next_visual_round - retrieved_round < len(FRAME_MAX_SIDES)
    }
    visible["_visual_frame_ages"] = {
        pointer: next_visual_round - retrieved_round
        for pointer, retrieved_round in next_frame_history.items()
    }
    return next_visual_round, next_frame_history


def _supersede_previous_views(messages: list[dict]) -> None:
    """Keep only the newest cumulative evidence view and images in conversation history."""
    keep_prefixes = ("Argument notices:", "Unmatched/stopped components:")
    for previous in messages:
        if previous.get("role") == "tool" and previous.get("content", "").startswith("Search "):
            old = previous["content"].splitlines()
            previous["content"] = "\n".join(
                [old[0], *(line for line in old[1:] if line.startswith(keep_prefixes))]
            )
        if previous.get("role") == "user" and isinstance(previous.get("content"), list):
            previous["content"] = (
                "Earlier retrieved images are superseded by the newest cumulative view."
            )


def final_answer_payload(payload: dict) -> dict:
    """Force the terminal tool after the retrieval-round budget is exhausted."""
    return {
        **payload,
        "messages": [
            *payload["messages"],
            {
                "role": "user",
                "content": (
                    "The retrieval budget is exhausted. No retrieval tools are available. "
                    "Choose the best-supported option from the evidence already returned, even if uncertain. "
                    "Call final_answer with choice A, B, C, or D now."
                ),
            },
        ],
        "tools": [FINAL_ANSWER_TOOL],
        "tool_choice": {"type": "function", "function": {"name": "final_answer"}},
        "parallel_tool_calls": False,
    }


def evaluate(
    row,
    *,
    args,
    memory,
    resources,
    embedder,
    embedding_lock,
    frame_index,
    frame_encode_text,
    token_counter,
    recent_builder,
    frame_materializer=None,
):
    started = time.monotonic()
    row_id = str(row["ID"])
    trace_path = (
        args.output_dir / "traces" / f"{_safe_slug(row_id)}.json" if args.save_traces else None
    )
    trace = (
        {
            "id": row_id,
            "rounds": [],
            "tools": [],
            "max_rounds": MAX_ROUNDS,
            "retrieval_rounds": 0,
            "final_answer_counts_as_retrieval": False,
            "retrieval_mode": "search",
            "max_search_nodes": MAX_SEARCH_NODES,
        }
        if trace_path is not None
        else None
    )
    retrieval_rounds = 0
    successful_retrieval_calls = 0
    primitive_calls = 0
    tool_errors: list[str] = []
    last_search_succeeded = False
    final_answer = None
    record = {
        "id": row_id,
        "question": row["question"],
        **{key: row[key] for key in ("type", "domain", "sub_category") if key in row},
        "choices": _choices(row),
        "expected": row.get("answer"),
        "status": "running",
        "answer_score": {
            "passed": False,
            "choice": None,
            "expected_choice": row.get("answer"),
        },
    }
    usage: dict[str, int] = {}
    try:
        runtime = _query_runtime(row, memory)
        recent = recent_builder.build(str(runtime["reference_time"]))
        recent_events = list(recent.get("events", []))
        vectors: dict[str, list[float]] = {}
        with embedding_lock:
            recent_vectors = (
                dict(
                    zip(
                        [str(event["id"]) for event in recent_events],
                        embedder.encode_documents(
                            [evidence_note_recent_document(event) for event in recent_events]
                        ),
                    )
                )
                if recent_events
                else {}
            )
        lines: list[str] = []
        visual_round, frame_history = 0, {}
        ledger = AgentEvidenceLedger()
        messages = [
            {"role": "system", "content": system_prompt()},
            {
                "role": "user",
                "content": (
                    query_input(runtime, row)
                    + "\n\nChoices: "
                    + json.dumps(record["choices"], ensure_ascii=False)
                ),
            },
        ]
        search_operations_used = 0

        def request(payload: dict, turn: int, phase: str) -> dict:
            body = post_json(
                "/chat/completions",
                payload,
                args.timeout,
                base_url=args.api_base_url,
                max_attempts=3,
            )
            message = body["choices"][0]["message"]
            if trace is not None:
                trace["rounds"].append(
                    {
                        "turn": turn,
                        "phase": phase,
                        "message": message,
                        "usage": body.get("usage"),
                        "finish_reason": body["choices"][0].get("finish_reason"),
                        "tool_choice": payload["tool_choice"],
                        "available_tools": [tool["function"]["name"] for tool in payload["tools"]],
                        "parallel_tool_calls": payload["parallel_tool_calls"],
                    }
                )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                usage[key] = usage.get(key, 0) + int(body.get("usage", {}).get(key, 0))
            if message.get("content") or message.get("tool_calls"):
                messages.append(
                    {
                        key: value
                        for key, value in message.items()
                        if key in {"role", "content", "tool_calls", "reasoning_content"}
                        and value is not None
                    }
                )
            if trace_path is not None:
                write_json(trace_path, trace, compact=True)
            return message

        for turn in range(MAX_ROUNDS + 1):
            current_messages = [
                {
                    **messages[0],
                    "content": (
                        messages[0]["content"] + f"\n\nSearch calls used: {turn}/{MAX_ROUNDS}. "
                        f"You may search {MAX_ROUNDS - turn} more time(s)."
                    ),
                },
                *messages[1:],
            ]
            payload = {
                "model": args.model,
                "messages": current_messages,
                "temperature": args.temperature,
                **_sampling_options(args.model),
            }
            if args.reasoning_effort:
                payload["reasoning_effort"] = args.reasoning_effort
            if turn < MAX_ROUNDS:
                tools = available_tools(include_final=bool(ledger.calls))
                payload.update(
                    tools=tools,
                    tool_choice="required",
                    parallel_tool_calls=False,
                )
            else:
                payload = final_answer_payload(payload)

            message = request(payload, turn, "retrieve" if turn < MAX_ROUNDS else "final")
            calls = message.get("tool_calls") or []
            if len(calls) != 1:
                if trace is not None:
                    trace["rounds"][-1]["protocol_error"] = (
                        f"Expected one tool call, got {len(calls)}"
                    )
                raise EvaluationError(f"Agent requires exactly one tool call, got {len(calls)}")

            if calls[0]["function"]["name"] == "final_answer":
                if trace is not None:
                    trace["rounds"][-1]["phase"] = "final"
                params = json.loads(calls[0]["function"]["arguments"])
                if (
                    not isinstance(params, dict)
                    or set(params) != {"choice"}
                    or params["choice"] not in ("A", "B", "C", "D")
                ):
                    raise EvaluationError("final_answer arguments do not match the answer schema")
                if turn < MAX_ROUNDS and not ledger.calls:
                    raise EvaluationError("final_answer requires a preceding retrieval result")
                choice = params["choice"]
                final_answer = {
                    "call": calls[0],
                    "choice": choice,
                    "forced_by_round_limit": turn == MAX_ROUNDS,
                }
                if trace is not None:
                    trace["final_answer"] = final_answer
                record.update(
                    status="complete",
                    answer_score=_score_choice(
                        choice, str(row.get("answer", "")).upper(), record["choices"]
                    ),
                )
                break

            if turn == MAX_ROUNDS:
                raise EvaluationError("Only final_answer is allowed after three retrieval rounds")

            image_content = []
            for call in calls:
                tool_started = time.monotonic()
                log: dict = {"call": call} if trace is not None else {}
                call_primitive_calls = 0
                try:
                    name = call["function"]["name"]
                    params = json.loads(call["function"]["arguments"])
                    if name == "visual" and isinstance(params, dict) and "nodes" not in params:
                        params = {"nodes": [{**params, "type": "visual"}]}
                    elif name != "search":
                        raise ValueError(
                            "Use search with nodes; visual is a node type, not a separate tool"
                        )
                    raw_search_arguments = deepcopy(params) if trace is not None else None
                    steps, params = parse_search(params, ledger)
                    if trace is not None:
                        if raw_search_arguments != params:
                            log["normalized_search_arguments"] = deepcopy(params)
                        log["search_nodes"] = params["nodes"]
                        log["argument_notices"] = params.get("_argument_notices", [])

                    ref = f"s{turn + 1}"
                    # Keep query batches stable when a visual query is reused for an Event.
                    terms = list(
                        dict.fromkeys(
                            step["params"]["query"] for step in steps if step["params"].get("query")
                        )
                    )
                    missing = [term for term in terms if term not in vectors]
                    if missing:
                        with embedding_lock:
                            vectors.update(zip(missing, embedder.encode_queries(missing)))
                    executor = FrameVectorMemoryExecutor(
                        resources,
                        query_time=runtime["reference_time"],
                        query_vectors=vectors,
                        supplemental_events=recent_events,
                        supplemental_event_vectors=recent_vectors,
                        **RETRIEVAL_OPTIONS,
                    )
                    executor.configure_frame_index(frame_index, frame_encode_text)
                    attach_evidence_note_routes(executor)

                    completed, diagnostic = execute_search(executor, ledger, steps, params, ref)
                    call_primitive_calls = diagnostic["operation_count"]
                    search_operations_used += call_primitive_calls
                    if trace is not None:
                        trace["search_operations_used"] = search_operations_used
                        log["path_search"] = diagnostic

                    candidate_ledger = deepcopy(ledger)
                    for step in completed:
                        execution = step["execution"]
                        merged = execution["answerer_evidence_bundle"]
                        _assert_evidence_available_at(
                            executor._public_result(merged), runtime["reference_time"]
                        )
                        visible, allocation = candidate_ledger.add(
                            step["ref"],
                            step["name"],
                            step["params"],
                            merged,
                        )
                    if trace is not None:
                        log["selected_inputs"] = {
                            step["ref"]: step["selections"] for step in completed
                        }
                        log["retrieval_execution"] = [
                            entry
                            for step in completed
                            for entry in step["execution"]["execution_trace"]
                        ]
                        log["primitive_calls"] = call_primitive_calls

                    next_visual_round, next_frame_history = _update_visual_frame_history(
                        candidate_ledger, len(ledger.calls), visual_round, frame_history, visible
                    )
                    visual_text_projection = prepare_visual_view(
                        candidate_ledger,
                        visible,
                        executor,
                        next_frame_history,
                        next_visual_round,
                        runtime,
                    )
                    if trace is not None:
                        log["visual_text_projection"] = visual_text_projection
                        allocation.update(
                            displayed_events=len(visible["events"]),
                            displayed_evidence_note=len(visible["evidence_note"]),
                            token_count=token_counter.count_text(visible["_evidence_text"]),
                        )
                    frame_blocks = prepare_frame_blocks(visible, args.data_dir, frame_materializer)
                    answer_text = make_answerer_text(row["question"], record["choices"], visible)
                    content, frame_meta = group_visual_content(answer_text, frame_blocks, visible)
                    text = content[0]["text"]
                    ledger = candidate_ledger
                    visual_round, frame_history = next_visual_round, next_frame_history
                    lines.append(
                        f"{ref} = {name}("
                        + ", ".join(f"{key}={value!r}" for key, value in params.items())
                        + ")"
                    )
                    _supersede_previous_views(messages)

                    result_text = f"Search {ref[1:]}\n{text}"
                    if params.get("_argument_notices"):
                        result_text += "\nArgument notices: " + "; ".join(
                            params["_argument_notices"]
                        )
                    if diagnostic["stopped"]:
                        result_text += "\nUnmatched/stopped components: " + "; ".join(
                            diagnostic["stopped"]
                        )
                    image_content = content[1:]
                    if trace is not None:
                        log.update(
                            reference=ref,
                            allocation=allocation,
                            frames=frame_meta,
                            event_image_groups=visible.get("_event_image_groups", []),
                            events=list(
                                dict.fromkeys(
                                    eid
                                    for step in ledger.calls[-len(completed) :]
                                    for eid in step["events"]
                                )
                            ),
                            evidence_note=list(
                                dict.fromkeys(
                                    fid
                                    for step in ledger.calls[-len(completed) :]
                                    for fid in step["evidence_note"]
                                )
                            ),
                            tool_result=deepcopy(ledger.calls[-len(completed) :]),
                            evidence_text=text,
                            frame_labels=_content_text_blocks(content[1:]),
                        )
                    successful_retrieval_calls += 1
                    last_search_succeeded = True
                except Exception as exc:
                    last_search_succeeded = False
                    result_text = (
                        f"Tool error: {type(exc).__name__}: {exc}. "
                        f"Correct the arguments and retry. "
                        f"Known Event anchors: {list(ledger.labels.values())}."
                    )
                    tool_errors.append(result_text)
                    if trace is not None:
                        log["error"] = result_text
                retrieval_rounds += 1
                primitive_calls += call_primitive_calls
                if trace is not None:
                    log["seconds"] = round(time.monotonic() - tool_started, 3)
                    trace["tools"].append(log)
                    trace["retrieval_rounds"] = retrieval_rounds
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": result_text}
                )
                if trace_path is not None:
                    write_json(trace_path, trace, compact=True)

            if image_content:
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Images from the latest evidence ledger. "
                                    "Labels identify this tool response; verify the actual pixels."
                                ),
                            },
                            *image_content,
                        ],
                    }
                )
        else:
            raise EvaluationError("Agent exceeded round limit")

        record.update(
            tool_history="\n".join(lines),
            usage={"agent": usage},
            evidence={
                **({"agent_trace": str(trace_path)} if trace_path is not None else {}),
                "tool_calls": retrieval_rounds,
                "retrieval_rounds": retrieval_rounds,
                "primitive_calls": primitive_calls,
                "final_answer_tool": final_answer,
            },
            evidence_note_recent={
                key: recent.get(key)
                for key in ("status", "parent_count", "evidence_note_count", "model_calls")
            },
        )
    except Exception as exc:
        record.update(status=_error_kind(exc), error=f"{type(exc).__name__}: {exc}")
        record["answer_score"]["passed"] = False

    if tool_errors:
        record["retrieval_errors"] = tool_errors
        if record["status"] == "complete" and not last_search_succeeded:
            record.update(status="retrieval_error", error=tool_errors[0])
            record["answer_score"]["passed"] = False

    record["successful_retrieval_calls"] = successful_retrieval_calls
    record["tool_errors"] = tool_errors
    record["usage"] = {"agent": usage}
    record["timings_seconds"] = {"total": round(time.monotonic() - started, 3)}
    if trace is not None:
        trace["result"] = record
        write_json(trace_path, trace, compact=True)
    return record
