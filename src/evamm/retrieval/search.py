"""Single-call relational retrieval, tool execution, and joint path search."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from heapq import heappop, heappush
from itertools import product

from . import evidence_set
from .config import (
    AROUND_WINDOW_SECONDS,
    BEAM_WIDTH,
    FRAMES_PER_EVENT,
    MAX_SEARCH_NODES,
    PATH_TOP_K,
    convert_video_time_range,
    is_video_presentation,
)
from .ranking import (
    branch_states_compatible,
    extend_prebound_branches,
    merge_dependency_branch_states,
    path_score,
    seed_branches,
)
from .tools import (
    PARAMETERS,
    RELATIONS,
    RetrievalCall,
    normalize_arguments,
    normalize_reference,
    select_evidence,
    validate_arguments,
    validate_time_range,
)

# Native retrieval call execution


def retrieve(executor, call, bindings, *, visual_top_k: int | None = None):
    results, trace = {}, []
    for ref, subset in bindings.items():
        subset = evidence_set.as_evidence_set(deepcopy(subset), ref)
        for group in subset.get("groups", []):
            group["source_steps"] = list(dict.fromkeys([*group.get("source_steps", []), ref]))
        results[ref] = subset
        trace.append(
            {
                "step_id": ref,
                "op": "AGENT_SUBSET",
                "source": "explicit selected evidence",
                "event_ids": evidence_set.event_ids(subset),
                "evidence_note_ids": evidence_set.evidence_note_ids(subset),
                "visual_ids": evidence_set.visual_ids(subset),
                "retry_count": 0,
                "result": executor._public_result(subset),
            }
        )
    root = call.op == "EVENT" and not call.refs
    executor._branch_candidate_mode = root
    executor._branch_dependent_mode = call.op == "EVENT" and bool(call.refs)
    try:
        if call.op == "EVENT":
            result, retries = executor._event(call, results)
        elif call.op == "VISUAL":
            if visual_top_k is None:
                raise ValueError("Visual retrieval requires a frame top-k")
            result, retries = executor._visual(call, results, top_k=visual_top_k)
        else:
            raise ValueError("Unsupported retrieval operation " + call.op)
    finally:
        executor._branch_candidate_mode = executor._branch_dependent_mode = False
    diagnostic = None
    if root:
        result = seed_branches(call.step_id, result, width=BEAM_WIDTH)
        diagnostic = result.pop("_branch_ranking_diagnostic", None)
    elif call.op == "EVENT":
        merge_dependency_branch_states(result)
        result, diagnostic = extend_prebound_branches(call, result, BEAM_WIDTH)
    result = evidence_set.as_evidence_set(result, call.step_id)
    for group in result.get("groups", []):
        group["source_steps"] = list(dict.fromkeys([*group.get("source_steps", []), call.step_id]))
    row = {
        "step_id": call.step_id,
        "op": call.op,
        "source": call.source,
        "event_ids": evidence_set.event_ids(result),
        "evidence_note_ids": evidence_set.evidence_note_ids(result),
        "visual_ids": evidence_set.visual_ids(result),
        "retry_count": retries,
        "result": executor._public_result(result),
    }
    if diagnostic is not None:
        row["branch_ranking"] = diagnostic
    failure = evidence_set.evidence_failure_reasons(result)
    if failure:
        row.update(evidence_insufficient=True, evidence_insufficient_reasons=failure)
    trace.append(row)
    return {
        "answerer_evidence_bundle": {
            **deepcopy(result),
            "retrieval_steps": [{"id": call.step_id, "op": call.op, **call.args}],
        },
        "execution_trace": trace,
    }


def execute_tool(
    executor,
    ledger,
    name,
    params,
    result_ref,
    *,
    bound_inputs=None,
    visual_top_k: int | None = None,
):
    validate_arguments(name, params)
    params = {
        key: normalize_reference(value) if key in RELATIONS else value
        for key, value in params.items()
    }
    bindings, selections, subset_keys, args = {}, {}, {}, {}
    for key, value in params.items():
        if value is None:
            if key in RELATIONS:
                raise ValueError(f"{key} cannot be null; select an explicit Event subset")
            continue
        if key in RELATIONS:
            if key in (bound_inputs or {}):
                sid, subset = bound_inputs[key]
                if not evidence_set.event_ids(subset) or not evidence_set.has_selected_targets(
                    subset
                ):
                    raise ValueError(
                        f"{key} program result has no selected Event candidates; refine the search"
                    )
                bindings[sid] = subset
                selections[key] = [
                    {"label": value, "kind": "program_result", "source_id": eid}
                    for eid in evidence_set.event_ids(subset)
                ]
                args[key] = sid
                continue
            labels = [value] if isinstance(value, str) else value
            if (
                not isinstance(labels, list)
                or not labels
                or any(not isinstance(x, str) for x in labels)
            ):
                raise ValueError(f"{key} requires a nonempty explicit Event subset")
            canonical = tuple(sorted(set(labels)))
            sid = subset_keys.get(canonical)
            if sid is None:
                sid = f"{result_ref.upper()}A{1001 + len(bindings)}"
                bindings[sid], audit = select_evidence(
                    executor, ledger, list(canonical), sid, argument=key
                )
                subset_keys[canonical] = sid
            else:
                _, audit = select_evidence(executor, ledger, list(canonical), sid, argument=key)
            selections[key], args[key] = audit, sid
        elif key == "time_range":
            if isinstance(value, str) and value.upper() == "FULL":
                args[key] = "FULL"
            else:
                normalized = (
                    convert_video_time_range(value)
                    if is_video_presentation() and isinstance(value, str)
                    else value
                )
                args[key] = validate_time_range(
                    normalized,
                    timezone=executor.memory.get("scope", {}).get("timezone") or "+08:00",
                )
        elif key in {"people", "keywords"}:
            values = [value] if isinstance(value, str) else value
            if (
                not isinstance(values, list)
                or (key == "people" and not values)
                or any(not isinstance(v, str) or not v.strip() for v in values)
            ):
                raise ValueError(f"{key} must contain nonempty strings")
            args[key] = [v.strip() if key == "keywords" else v for v in values]
        else:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a nonempty string")
            args[key] = value
    refs = ()
    if name == "visual" and "during" in args:
        refs = (args["during"],)
    relative = []
    relations = ["BEFORE", "AFTER", "AROUND"]
    for relation in relations:
        if relation.lower() in args:
            anchor = args[relation.lower()]
            relative.append({"relation": relation, "anchor": anchor})
            refs = tuple(dict.fromkeys((anchor, *refs) if name == "event" else (*refs, anchor)))
    if relative:
        args["relative_constraints"] = relative
    call = RetrievalCall(
        result_ref.upper(),
        name.upper(),
        args,
        refs,
        name + "(" + ", ".join(f"{k}={v!r}" for k, v in params.items()) + ")",
    )
    return retrieve(executor, call, bindings, visual_top_k=visual_top_k), selections


# Multi-node relational path search


def parse_search(params, ledger):
    if isinstance(params, str):
        params = json.loads(params)
    if (
        not isinstance(params, dict)
        or "nodes" not in params
        or set(params) - {"nodes", "time_range"}
    ):
        raise ValueError(
            "Put node parameters inside the nodes array, not at the top level of search"
        )
    params, notices = normalize_arguments(params)
    nodes = params["nodes"]
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= MAX_SEARCH_NODES:
        raise ValueError("nodes requires 1-3 items")
    steps, accepted, defined = [], [], {}
    for node in nodes:
        try:
            step = _parse_node(node, ledger, defined)
        except ValueError as exc:
            label = repr(node.get("query", "")) if isinstance(node, dict) else "?"
            notices.append(f"Query {label} was not executed: {exc}")
            continue
        defined[step["variable"]] = step["name"]
        steps.append(step)
        accepted.append(node)
    if not steps:
        raise ValueError("; ".join(notices) or "No valid search nodes")
    params["nodes"] = accepted
    params["_argument_notices"] = notices
    return steps, params


def _parse_node(node, ledger, defined):
    if not isinstance(node, dict) or not {"id", "type", "query"} <= set(node):
        raise ValueError("each node requires id, type and query")
    nid, kind = node["id"], node["type"]
    if not isinstance(nid, str) or not re.fullmatch(r"n[1-9][0-9]*", nid) or nid in defined:
        raise ValueError("invalid internal step position")
    if kind not in ("event", "visual"):
        raise ValueError("node type must be event or visual")
    if kind == "visual" and "visual" in defined.values():
        raise ValueError("Only one visual node is allowed per search")
    args = {k: v for k, v in node.items() if k not in {"id", "type"} and v is not None}
    value = args.get("time_range")
    if value is not None and not (isinstance(value, str) and value.upper() == "FULL"):
        args["time_range"] = node["time_range"] = validate_time_range(value)
    allowed = set(PARAMETERS[kind]["properties"])
    if set(args) - allowed or not isinstance(args.get("query"), str) or not args["query"].strip():
        raise ValueError(f"{kind} nodes require a nonempty query and supported arguments")
    refs = {}
    for key in (key for key in RELATIONS if key in args):
        value = args[key]
        if isinstance(value, str) and value.startswith("Node"):
            match = re.fullmatch(r"Node([1-9][0-9]*)", value)
            source = f"n{match[1]}" if match else None
            if match is None or int(match[1]) >= int(nid[1:]) or defined.get(source) != "event":
                raise ValueError(
                    "Node references must name an earlier valid Event node in the current nodes array; use an existing Event or Frame label for evidence from earlier calls"
                )
            refs[key] = source
            continue
        values = [value] if isinstance(value, str) else value
        if (
            not isinstance(values, list)
            or not values
            or any(
                not isinstance(label, str)
                or (
                    label not in ledger.labels.values()
                    and label not in ledger.frame_labels.values()
                )
                for label in values
            )
        ):
            raise ValueError(
                "Relations require existing Event or Frame labels or an earlier Node reference"
            )
        args[key] = list(dict.fromkeys(label for label in values))
    return {"variable": nid, "name": kind, "params": args, "references": refs}


def _subset(executor, eid, ref, state):
    data = executor.get_event_evidence(eid)
    if data is None:
        raise ValueError("referenced Event is unavailable")
    group = evidence_set.make_group(
        ref + ".0",
        events=[{**data["event"], "evidence_note": data["evidence_note"]}],
        source_steps=[ref],
        selection_roles={"selected_event_ids": [eid]},
    )
    group["_branch_state"] = deepcopy(state)
    return evidence_set.rebuild([group])


def relation_witnesses(executor, steps, nodes, selections, anchor_bindings):
    output = []
    for step in steps:
        target = executor.events.get(nodes.get(step["variable"], ""))
        for relation in (key for key in RELATIONS if key in step["params"]):
            if relation in step["references"]:
                aids = [nodes.get(step["references"][relation])]
            else:
                aids = [
                    s["source_id"]
                    for s in selections.get(step["variable"], {}).get(relation, [])
                    if s["source_id"] in anchor_bindings.values()
                ]
            for aid in aids:
                anchor = executor.events.get(aid)
                if not anchor:
                    continue
                source_match = None
                bases = []
                if target and relation in {"before", "after"}:
                    for tb, ts in [
                        ("source_time", target),
                        *[("ref_time", r) for r in target.get("ref_time", [])],
                    ]:
                        for ab, ar in [
                            ("source_time", anchor),
                            *[("ref_time", r) for r in anchor.get("ref_time", [])],
                        ]:
                            ok = (
                                executor._time(ts["end_time"]) <= executor._time(ar["start_time"])
                                if relation == "before"
                                else executor._time(ts["start_time"])
                                >= executor._time(ar["end_time"])
                            )
                            if ok:
                                bases.append(
                                    {
                                        "target_basis": tb,
                                        "anchor_basis": ab,
                                        "target_interval": [ts["start_time"], ts["end_time"]],
                                        "anchor_interval": [ar["start_time"], ar["end_time"]],
                                    }
                                )
                    source_match = any(
                        x["target_basis"] == x["anchor_basis"] == "source_time" for x in bases
                    )
                output.append(
                    {
                        "node": step["variable"],
                        "relation": relation.upper(),
                        "anchor_id": aid,
                        "anchor_frame_label": anchor.get("_frame_anchor_label"),
                        "target_source_interval": [target["start_time"], target["end_time"]]
                        if target
                        else None,
                        "target_id": nodes.get(step["variable"]),
                        "source_time_match": source_match,
                        "temporal_witnesses": bases,
                        "anchor_source_interval": [anchor["start_time"], anchor["end_time"]],
                        "anchor_ref_time": anchor.get("ref_time", []),
                        "around_seconds": AROUND_WINDOW_SECONDS if relation == "around" else None,
                    }
                )
    return output


def _visual_matches(execution, selections):
    """Keep each frame's actual relation bindings, including overlapping scopes."""
    bundle = execution["answerer_evidence_bundle"]
    call = next((s for s in bundle.get("retrieval_steps", []) if s["op"] == "VISUAL"), {})
    refs = {c["relation"].lower(): c["anchor"] for c in call.get("relative_constraints", [])}
    if call.get("during"):
        refs["during"] = call["during"]
    frames = {f["id"]: f for f in bundle.get("visual_occurrences", [])}
    matches = []
    for source in bundle.get("groups", []):
        if not source.get("visual_occurrence_ids"):
            continue
        group = dict(source)
        merge_dependency_branch_states({"groups": [group]})
        bindings = (group.get("_branch_state") or {}).get("bindings", {})
        selected = {
            relation: [a for a in values if bindings.get(refs.get(relation)) == a["source_id"]]
            for relation, values in selections.items()
        }
        if any(values and not selected[relation] for relation, values in selections.items()):
            raise ValueError("Visual result has no concrete binding for a selected relation")
        anchors = {
            refs[relation]: a["source_id"]
            for relation, values in selected.items()
            for a in values
            if a.get("kind") == "event"
        }
        for fid in source["visual_occurrence_ids"]:
            matches.append((frames[fid], anchors, selected))
    return matches


def _covered_event_paths(executor, steps, pools, refs):
    """Find full witnesses before pruning; merge ranked suffixes only as needed."""
    if any(not pool for pool in pools):
        return []
    variables = [s["variable"] for s in steps]
    ids = [list(pool) for pool in pools]
    edges = {}
    scopes = {}
    for j, step in enumerate(steps):
        inherited = None
        for rel, variable in step["references"].items():
            i = variables.index(variable)
            scope = scopes[i]
            if inherited and scope:
                inherited = executor._intersect_ranges(inherited, scope)
                if inherited is None:
                    return []
            else:
                inherited = inherited or scope
            key = (i, j)
            for eid in ids[i]:
                anchor = executor.events[eid]
                if rel in {"before", "after"}:
                    legal = executor._event_filter_ids(scope, **{rel: anchor}) - {eid}
                else:
                    legal = {
                        e["id"] for e in executor._context_candidates(anchor, rel.upper(), scope)
                    }
                edges.setdefault(key, {}).setdefault(eid, set(ids[j])).intersection_update(legal)
        explicit = step["params"].get("time_range")
        if explicit == "FULL":
            explicit = None
        elif explicit:
            explicit = validate_time_range(
                explicit, timezone=executor.memory.get("scope", {}).get("timezone") or "+08:00"
            )
        scopes[j] = executor._intersect_ranges(inherited, explicit)
        if inherited and explicit and scopes[j] is None:
            return []
        if inherited:
            allowed = executor._event_filter_ids(inherited)
            ids[j] = [eid for eid in ids[j] if eid in allowed]

    last = len(ids) - 1
    top = {(i, eid) for i, pool in enumerate(pools) for eid in list(pool)[:5]}
    weights = [1.25 if step["references"] else 1.0 for step in steps]
    gains = [
        {eid: path_score({"n": dict(row, weight=weights[i])}) for eid, row in pool.items()}
        for i, pool in enumerate(pools)
    ]
    last_order = sorted(ids[last], key=lambda e: (-gains[last][e], e))
    bits = {eid: 1 << i for i, eid in enumerate(last_order)}
    full_mask = (1 << len(last_order)) - 1
    masks = {
        i: {eid: sum(bits[e] for e in targets if e in bits) for eid, targets in allowed.items()}
        for (i, j), allowed in edges.items()
        if j == last
    }

    def pop_suffix(mask):
        bit = mask & -mask
        return last_order[bit.bit_length() - 1], mask ^ bit

    heap, witnesses = [], {}

    def rank(path):
        return (-sum(gains[i][eid] for i, eid in enumerate(path)), path)

    def remember(path, keys):
        item = rank(path)
        for key in keys:
            if key not in witnesses or item < witnesses[key]:
                witnesses[key] = item

    for prefix in product(*ids[:-1]):
        if any(
            prefix[j] not in allowed[prefix[i]] for (i, j), allowed in edges.items() if j < last
        ):
            continue
        suffix = full_mask
        for i, allowed in masks.items():
            suffix &= allowed[prefix[i]]
        if not suffix:
            continue
        eid, rest = pop_suffix(suffix)
        first = prefix + (eid,)
        heappush(heap, (*rank(first), rest))
        remember(first, top.intersection(enumerate(prefix)))
        for i, eid in top:
            if i == last and suffix & bits.get(eid, 0):
                remember(prefix + (eid,), [(i, eid)])
    remaining = set(witnesses)
    reserved = []
    options = sorted(set(witnesses.values()))
    while remaining:
        _, path = max(options, key=lambda item: len(remaining.intersection(enumerate(item[1]))))
        reserved.append(path)
        remaining.difference_update(enumerate(path))
    chosen = set(reserved)
    fill = []
    while heap and len(chosen) < PATH_TOP_K:
        _, path, rest = heappop(heap)
        if path not in chosen:
            chosen.add(path)
            fill.append(path)
        if rest:
            eid, rest = pop_suffix(rest)
            heappush(heap, (*rank(path[:-1] + (eid,)), rest))
    result = []
    for path in sorted(reserved, key=rank) + fill:
        bindings = dict(zip(variables, path))
        scores = {sid: dict(pools[i][path[i]], weight=weights[i]) for i, sid in enumerate(refs)}
        result.append(
            {
                "bindings": bindings,
                "anchor_bindings": {},
                "state": {"step_scores": scores},
                "event_complete": True,
                "frame": None,
                "selections": {},
                "protected": path in reserved,
            }
        )
    return result


def _execute_component(executor, ledger, steps, original, ref):
    results, traces, selections, prefixes = {}, [], {}, []
    rows_by_id, refs = {}, {}
    stopped = None
    operation_count = 0
    event_steps = [s for s in steps if s["name"] == "event"]
    visual_step = next((s for s in steps if s["name"] == "visual"), None)
    visual_top_k = FRAMES_PER_EVENT if event_steps else PATH_TOP_K
    covered = []
    if (
        len(event_steps) > 1
        and not visual_step
        and all(
            not step["params"].get("people")
            and not ((set(step["params"]) & set(RELATIONS)) - step["references"].keys())
            for step in event_steps
        )
    ):
        pools, independent_refs = [], []
        for i, step in enumerate(event_steps):
            sid = f"{ref}p{i + 1}"
            params = {k: v for k, v in step["params"].items() if k not in step["references"]}
            execution, _ = execute_tool(executor, ledger, "event", params, sid)
            operation_count += 1
            traces.extend(execution["execution_trace"])
            bundle = execution["answerer_evidence_bundle"]
            rows_by_id.update({e["id"]: e for e in bundle.get("events", [])})
            pool = {}
            for group in bundle["groups"]:
                row = group.get("_branch_state", {}).get("step_scores", {}).get(sid.upper())
                if row and row["event_id"] in executor.events:
                    pool.setdefault(row["event_id"], row)
            pools.append(dict(sorted(pool.items(), key=lambda item: item[1]["rank"])))
            independent_refs.append(sid.upper())
        covered = _covered_event_paths(executor, event_steps, pools, independent_refs)
    for index, step in enumerate(event_steps if not covered else []):
        sid = f"{ref}n{index + 1}"
        bound = {k: results[v] for k, v in step["references"].items()}
        operation_count += 1
        try:
            execution, selected = execute_tool(
                executor, ledger, "event", step["params"], sid, bound_inputs=bound
            )
        except ValueError as exc:
            stopped = f"Node {step['variable']}: {exc}"
            break
        selections[step["variable"]] = selected
        traces.extend(execution["execution_trace"])
        bundle = execution["answerer_evidence_bundle"]
        rows_by_id.update({e["id"]: e for e in bundle.get("events", [])})
        refs[sid.upper()] = step["variable"]
        results[step["variable"]] = (sid.upper(), bundle)
        groups = [g for g in bundle.get("groups", []) if g.get("event_ids")]
        if not groups:
            stopped = "No Event matched node " + step["variable"]
            break
        prefixes = groups
    active = [
        step
        for step in event_steps
        if step["variable"] in results
        and any(g.get("event_ids") for g in results[step["variable"]][1].get("groups", []))
    ]
    consumed = {v for step in active for v in step["references"].values()}
    terminals = [step for step in active if step["variable"] not in consumed]
    if len(terminals) > 1:
        joined = [
            {"_branch_state": {"bindings": {}, "step_scores": {}, "score": 0.0, "matched_steps": 0}}
        ]
        for terminal in terminals:
            combined = []
            for left in joined:
                for right in results[terminal["variable"]][1].get("groups", []):
                    state = right.get("_branch_state")
                    if state and branch_states_compatible(left["_branch_state"], state):
                        item = {
                            "_branch_state": deepcopy(left["_branch_state"]),
                            "_dependency_branch_states": [state],
                        }
                        merge_dependency_branch_states({"groups": [item]})
                        combined.append(item)
            combined.sort(
                key=lambda g: (
                    -g["_branch_state"].get("score", 0),
                    json.dumps(g["_branch_state"]["bindings"], sort_keys=True),
                )
            )
            joined = combined[:BEAM_WIDTH]
        prefixes = joined
    candidates = covered
    # All Event sinks must agree on every shared upstream instance.
    for group in prefixes:
        state = deepcopy(group.get("_branch_state") or {})
        bound = state.get("bindings", {})
        nodes = {refs[k]: eid for k, eid in bound.items() if k in refs}
        if not nodes:
            continue
        anchors = {k: eid for k, eid in bound.items() if k not in refs}
        candidates.append(
            {
                "bindings": nodes,
                "anchor_bindings": anchors,
                "state": state,
                "event_complete": len(nodes) == len(event_steps),
                "frame": None,
                "selections": dict(selections),
            }
        )
    visual_attempted = False
    if not event_steps:
        visual_attempted = True
        try:
            execution, selected_anchors = execute_tool(
                executor,
                ledger,
                "visual",
                visual_step["params"],
                ref + "v",
                visual_top_k=visual_top_k,
            )
            matches = _visual_matches(execution, selected_anchors)
        except ValueError as exc:
            stopped = f"Visual node {visual_step['variable']}: {exc}"
            execution = {"execution_trace": [], "answerer_evidence_bundle": {}}
            selected_anchors = {}
            matches = []
        selections[visual_step["variable"]] = selected_anchors
        traces.extend(execution["execution_trace"])
        candidates = [
            {
                "bindings": {},
                "anchor_bindings": dict(anchors),
                "state": {"bindings": {}, "step_scores": {}},
                "event_complete": True,
                "frame": deepcopy(f),
                "selections": {visual_step["variable"]: selected},
            }
            for f, anchors, selected in matches
        ]
    paired = []
    for index, candidate in enumerate(candidates):
        if visual_step and event_steps and candidate["event_complete"]:
            bound_inputs = {}
            for key, variable in visual_step["references"].items():
                eid = candidate["bindings"][variable]
                sid = results[variable][0]
                bound_inputs[key] = (sid, _subset(executor, eid, sid, candidate["state"]))
            visual_attempted = True
            try:
                execution, selected = execute_tool(
                    executor,
                    ledger,
                    "visual",
                    visual_step["params"],
                    f"{ref}v{index + 1}",
                    bound_inputs=bound_inputs,
                    visual_top_k=visual_top_k,
                )
                matches = _visual_matches(execution, selected)
            except ValueError as exc:
                stopped = f"Visual node {visual_step['variable']}: {exc}"
                candidate["complete"] = False
                paired.append(candidate)
                continue
            selections[visual_step["variable"]] = selected
            traces.extend(execution["execution_trace"])
            if matches:
                best = max(
                    (f for f, _, _ in matches),
                    key=lambda f: (f.get("frame_score", float("-inf")), str(f["id"])),
                )
                for frame, anchors, matched in matches:
                    if frame["raw_ptr"] == best["raw_ptr"]:
                        row = deepcopy(candidate)
                        row.update(frame=deepcopy(frame), complete=True)
                        row["anchor_bindings"].update(anchors)
                        row["selections"][visual_step["variable"]] = matched
                        paired.append(row)
                continue
        candidate["complete"] = candidate["event_complete"] and (
            not visual_step or candidate["frame"] is not None
        )
        paired.append(candidate)
    candidates = paired
    operation_count += int(visual_attempted)
    # All best frames compete in the same query's raw similarity order, never per-path normalized.
    ranked_frames = sorted(
        {c["frame"]["raw_ptr"]: c["frame"] for c in candidates if c["frame"]}.values(),
        key=lambda f: (-float(f["frame_score"]), str(f["raw_ptr"])),
    )
    ranks = {f["raw_ptr"]: i for i, f in enumerate(ranked_frames)}
    for c in candidates:
        scores = deepcopy(c["state"].get("step_scores", {}))
        if c["frame"]:
            f = c["frame"]
            scores["visual"] = {
                "event_id": f["id"],
                "score": float(f["frame_score"]),
                "rank": ranks[f["raw_ptr"]],
                "weight": 1.25,
            }
        c["step_scores"] = scores
        c["score"] = path_score(scores)
    candidates.sort(
        key=lambda c: (
            not c.get("protected", False),
            not c["complete"],
            -len(c["bindings"]),
            -c["score"],
            json.dumps(c["bindings"], sort_keys=True),
            str((c["frame"] or {}).get("raw_ptr", "")),
        )
    )
    unique, seen = [], set()
    for c in candidates:
        key = (
            tuple(sorted(c["bindings"].items())),
            tuple(sorted(c["anchor_bindings"].items())),
            (c["frame"] or {}).get("raw_ptr"),
        )
        if key not in seen:
            seen.add(key)
            unique.append(c)
    selected = unique[:BEAM_WIDTH]
    groups, paths = [], []
    for i, c in enumerate(selected):
        label = f"Branch{len(ledger.search_paths) + i + 1}"
        event_ids = [
            eid
            for eid in dict.fromkeys([*c["bindings"].values(), *c["anchor_bindings"].values()])
            if not eid.startswith("frame-anchor:")
        ]
        events = []
        for eid in event_ids:
            data = executor.get_event_evidence(eid)
            events.append(
                {**data["event"], **rows_by_id.get(eid, {}), "evidence_note": data["evidence_note"]}
            )
        frame = c["frame"]
        group = evidence_set.make_group(
            label,
            events=events,
            visuals=[frame] if frame else [],
            focus="event" if events else "visual",
            source_steps=[ref.upper()],
            selection_roles={
                "selected_event_ids": event_ids,
                "selected_visual_occurrence_ids": [frame["id"]] if frame else [],
            },
        )
        groups.append(group)
        paths.append(
            {
                "id": label,
                "bindings": c["bindings"],
                "anchor_bindings": c["anchor_bindings"],
                "event_ids": event_ids,
                "complete": c["complete"],
                "score": c["score"],
                "step_scores": c["step_scores"],
                "frame_id": frame["id"] if frame else None,
                "frame_raw_ptr": frame["raw_ptr"] if frame else None,
                "visual_similarity": frame.get("frame_score") if frame else None,
                "visual_status": "matched"
                if frame
                else "unmatched"
                if visual_step
                else "not_requested",
                "relations": relation_witnesses(
                    executor, steps, c["bindings"], c["selections"], c["anchor_bindings"]
                ),
                "nodes": deepcopy(original["nodes"]),
                "protected": c.get("protected", False),
                "stopped": stopped,
            }
        )
    explicit_anchors = {
        s["source_id"]
        for by_relation in selections.values()
        for values in by_relation.values()
        for s in values
        if s.get("kind") == "event" and not s["source_id"].startswith("frame-anchor:")
    }
    merged = evidence_set.rebuild(groups)
    merged.update(
        _search_paths=paths,
        _agent_selected_event_ids=sorted(explicit_anchors),
        retrieval_steps=[{"id": ref.upper(), "op": "EVENT"}],
    )
    arguments = {
        "nodes": [{k: v for k, v in node.items() if k != "id"} for node in original["nodes"]]
    }
    execution = {"answerer_evidence_bundle": merged, "execution_trace": traces}
    return [
        {
            "ref": ref,
            "name": "search",
            "params": arguments,
            "execution": execution,
            "selections": {
                k + ":" + rel: values
                for k, rels in selections.items()
                for rel, values in rels.items()
            },
        }
    ], {
        "paths": paths,
        "candidate_paths": len(unique),
        "complete_candidate_paths": sum(c["complete"] for c in unique),
        "internal_beam": BEAM_WIDTH,
        "retained_paths": len(paths),
        "operation_count": operation_count,
        "visual_scope_searches": sum(1 for c in candidates if visual_step and c["event_complete"]),
        "stopped": stopped,
    }


def _path_identity(path):
    positions = {node["id"]: i for i, node in enumerate(path["nodes"])}
    return (
        tuple(path["bindings"].get(node["id"]) for node in path["nodes"]),
        tuple(sorted(path["anchor_bindings"].values())),
        path["frame_raw_ptr"],
        tuple(
            sorted(
                (positions[edge["node"]], edge["relation"], edge["anchor_id"])
                for edge in path["relations"]
            )
        ),
    )


def execute_search(executor, ledger, steps, original, ref):
    labels = {label: ptr for ptr, label in ledger.frame_labels.items()}
    requested = {
        label
        for step in steps
        for key in RELATIONS
        for label in (step["params"].get(key) or [])
        if label in labels
    }
    anchors = {}
    for label in requested:
        ptr = labels[label]
        frame = next((item for item in ledger.visuals.values() if item.get("raw_ptr") == ptr), None)
        if frame is None:
            raise ValueError(f"{label} is no longer available")
        stamp = frame.get("capture_time") or frame.get("source_time") or frame["start_time"]
        if executor._time(stamp) > executor.query_time:
            raise ValueError(f"{label} is after current time")
        eid = "frame-anchor:" + ptr
        anchors[eid] = {
            "id": eid,
            "start_time": stamp,
            "end_time": stamp,
            "available_at": stamp,
            "_frame_anchor_label": label,
        }
    if not anchors:
        return _execute_search(executor, ledger, steps, original, ref)

    # The base Event mapping may be shared by concurrent questions.
    events, labels = executor.events, ledger.labels
    executor.events = events | anchors
    ledger.labels = labels | {eid: e["_frame_anchor_label"] for eid, e in anchors.items()}
    try:
        return _execute_search(executor, ledger, steps, original, ref)
    finally:
        executor.events, ledger.labels = events, labels


def _execute_search(executor, ledger, steps, original, ref):
    """Rank each connected component locally and share twenty result slots fairly."""
    components = []
    for step in steps:
        members = {step["variable"], *step["references"].values()}
        touching = [component for component in components if component & members]
        for component in touching:
            members.update(component)
            components.remove(component)
        components.append(members)
    components.sort(
        key=lambda members: min(i for i, s in enumerate(steps) if s["variable"] in members)
    )
    completed_parts, diagnostics, pools = [], [], []
    for index, members in enumerate(components, 1):
        local_steps = [step for step in steps if step["variable"] in members]
        local_original = {"nodes": [node for node in original["nodes"] if node["id"] in members]}
        completed, diagnostic = _execute_component(
            executor, ledger, local_steps, local_original, f"{ref}c{index}"
        )
        completed_parts.append(completed[0])
        diagnostics.append(diagnostic)
        bundle = completed[0]["execution"]["answerer_evidence_bundle"]
        pool = []
        for rank, (path, group) in enumerate(zip(bundle["_search_paths"], bundle["groups"]), 1):
            path.update(
                component=f"{ref}.C{index}",
                component_rank=rank,
                component_nodes=[s["variable"] for s in local_steps],
            )
            pool.append((path, group))
        pools.append(pool)
    # Deduplicate instance bindings before charging the shared display budget.
    chosen, seen, cursor = [], {}, 0
    while any(cursor < len(pool) for pool in pools):
        for pool in pools:
            if cursor >= len(pool):
                continue
            path, group = pool[cursor]
            key = _path_identity(path)
            source = {
                k: deepcopy(path[k])
                for k in ("component", "component_rank", "nodes", "bindings", "relations", "score")
            }
            if key in seen:
                retained = seen[key]
                retained["sources"].append(source)
                retained["bindings"].update(path["bindings"])
                retained["nodes"].extend(
                    node
                    for node in path["nodes"]
                    if node["id"] not in {n["id"] for n in retained["nodes"]}
                )
                continue
            if len(chosen) < PATH_TOP_K:
                path["sources"] = [source]
                chosen.append((path, group))
                seen[key] = path
        cursor += 1
    paths, groups = [], []
    for index, (path, group) in enumerate(chosen, 1):
        path["id"] = group["group_id"] = f"Branch{len(ledger.search_paths) + index}"
        group["source_steps"] = [ref.upper()]
        paths.append(path)
        groups.append(group)
    bundles = [c["execution"]["answerer_evidence_bundle"] for c in completed_parts]
    merged = evidence_set.rebuild(groups)
    merged.update(
        _search_paths=paths,
        _agent_selected_event_ids=sorted(
            {eid for b in bundles for eid in b["_agent_selected_event_ids"]}
        ),
        retrieval_steps=[{"id": ref.upper(), "op": "EVENT"}],
    )
    arguments = {
        "nodes": [{k: v for k, v in node.items() if k != "id"} for node in original["nodes"]]
    }
    execution = {
        "answerer_evidence_bundle": merged,
        "execution_trace": [e for c in completed_parts for e in c["execution"]["execution_trace"]],
    }
    return [
        {
            "ref": ref,
            "name": "search",
            "params": arguments,
            "execution": execution,
            "selections": {
                f"C{i}:{k}": v
                for i, c in enumerate(completed_parts, 1)
                for k, v in c["selections"].items()
            },
        }
    ], {
        "paths": paths,
        "component_count": len(components),
        "components": [{k: v for k, v in d.items() if k != "paths"} for d in diagnostics],
        "candidate_paths": sum(d["candidate_paths"] for d in diagnostics),
        "complete_candidate_paths": sum(d["complete_candidate_paths"] for d in diagnostics),
        "internal_beam": BEAM_WIDTH,
        "retained_paths": len(paths),
        "operation_count": sum(d["operation_count"] for d in diagnostics),
        "visual_scope_searches": sum(d["visual_scope_searches"] for d in diagnostics),
        "allocation": "round-robin across components; deduplicate instance bindings before total Top20",
        "stopped": [d["stopped"] for d in diagnostics if d["stopped"]],
    }
