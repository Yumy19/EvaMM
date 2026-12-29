"""Score and prune candidate paths across relational searches."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import log2
from typing import Any

from . import evidence_set
from .config import BRANCH_SCORE_POLICY


def path_score(steps: Mapping[str, Mapping[str, Any]]) -> float:
    """Sum weighted logarithmic rank gains over the bound search nodes."""
    return sum(
        (float(row["weight"]) * (1.0 / log2(int(row["rank"]) + 2)) for row in steps.values()),
        0.0,
    )


def _step_score(event: Mapping[str, Any], rank: int, weight: float) -> dict[str, Any]:
    return {
        "event_id": str(event["id"]),
        "rank": rank,
        "score": float(event["_branch_retrieval_score"]),
        "weight": weight,
    }


def _ranking_metadata(state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "score": round(state["score"], 6),
        "matched_steps": state["matched_steps"],
        "bindings": dict(state["bindings"]),
        **{key: deepcopy(state[key]) for key in ("step_scores", "score_policy") if key in state},
    }


def _rank_ids(events: list[Mapping[str, Any]]) -> dict[str, int]:
    """Rank by fused retrieval score, keeping the original order for ties."""
    ranked = sorted(events, key=lambda event: -float(event["_branch_retrieval_score"]))
    return {str(event["id"]): rank for rank, event in enumerate(ranked)}


def seed_branches(
    step_id: str,
    result: dict[str, Any],
    *,
    width: int,
) -> dict[str, Any]:
    """Create an initial ranked beam over root Event candidates."""
    if width < 1:
        raise ValueError("Branch beam width must be positive")
    events = list(result.get("events", ()))
    if not events:
        return result
    if any(e.get("_branch_retrieval_score") is None for e in events):
        raise ValueError("Branch ranking requires fused retrieval scores")
    ranks = _rank_ids(events)
    groups = []
    for i, event in enumerate(events):
        eid = str(event["id"])
        group = evidence_set.make_group(
            f"{step_id}.{i}",
            events=[event],
            focus="event",
            source_steps=[step_id],
            scope_time_range=result.get("scope_time_range"),
            scope_people=result.get("scope_people"),
        )
        steps = {step_id: _step_score(event, ranks[eid], 1.0)}
        group["_branch_state"] = {
            "bindings": {step_id: eid},
            "score": path_score(steps),
            "matched_steps": 1,
            "step_scores": steps,
            "score_policy": BRANCH_SCORE_POLICY,
        }
        groups.append(group)
    ranked = _ranked_groups(groups)
    selected_ids = {id(group) for group in ranked[:width]}
    selected = [group for group in groups if id(group) in selected_ids]
    for group in selected:
        group["branch_ranking"] = _ranking_metadata(group["_branch_state"])
    output = _rebuild(selected, result)
    if len(groups) > width:
        output["_branch_ranking_diagnostic"] = {
            "candidate_branches": len(groups),
            "retained_branches": len(selected),
            "pruned_branches": len(groups) - len(selected),
            "beam_width": width,
            "ranking_basis": "root_event_evidence",
        }
    return output


def _ranked_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (group for group in groups if isinstance(group.get("_branch_state"), Mapping)),
        key=lambda group: (
            -group["_branch_state"]["matched_steps"],
            -group["_branch_state"]["score"],
            str(group["group_id"]),
        ),
    )


def _project_target(group: Mapping[str, Any], target: str) -> dict[str, Any]:
    """Split a multi-target result without crossing its original scope branch."""
    child = dict(group)
    child["event_ids"] = [target]
    child["_event_rows"] = {target: group["_event_rows"][target]}
    if "selection_roles" in child and isinstance(child["selection_roles"], Mapping):
        roles = deepcopy(dict(child["selection_roles"]))
        roles["selected_event_ids"] = [target]
        roles["selected_evidence_note_ids"] = [
            fid
            for fid in roles.get("selected_evidence_note_ids", ())
            if str(fid) in group.get("_evidence_note_rows", {})
            and str(group["_evidence_note_rows"][str(fid)].get("event_id")) == target
        ]
        child["selection_roles"] = roles
    if group.get("branches"):
        child["branches"] = [
            dict(
                branch,
                events=[
                    event for event in branch.get("events", ()) if str(event.get("id")) == target
                ],
            )
            for branch in group["branches"]
            if any(str(e.get("id")) == target for e in branch.get("events", ()))
        ]
    # A retrieved target must not silently inherit another target's scope.
    child.pop("_scope_event_ids", None)
    child.pop("_scope_branches", None)
    return child


def extend_prebound_branches(
    step: Any,
    result: dict[str, Any],
    width: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Rank dependent Event targets with prebound dependencies."""
    if width < 1:
        raise ValueError("Branch beam width must be positive")
    expanded = []
    for group in result.get("groups", ()):
        state = group.get("_branch_state")
        if not isinstance(state, Mapping) or not group.get("event_ids"):
            expanded.append(group)
            continue
        for event_id in group.get("event_ids", ()):
            target = str(event_id)
            if target not in group.get("_event_rows", {}):
                continue
            child = _project_target(group, target)
            child["_branch_state"] = deepcopy(dict(state))
            child["_branch_state"]["bindings"][step.step_id] = target
            expanded.append(child)

    return _rank_targets(step, result, expanded, width)


def _rank_targets(
    step: Any,
    result: dict[str, Any],
    expanded: list[dict[str, Any]],
    width: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Give a target the same rank across all paths that reach it."""
    candidates = [g for g in expanded if isinstance(g.get("_branch_state"), Mapping)]
    if not candidates:
        return result, None

    candidate_events = {
        str(event_id): event
        for group in candidates
        for event_id, event in group.get("_event_rows", {}).items()
        if isinstance(event, Mapping)
    }
    if any(event.get("_branch_retrieval_score") is None for event in candidate_events.values()):
        raise ValueError("Dependent Branch Ranking received an Event without its retrieval score")
    target_ranks = _rank_ids(list(candidate_events.values()))
    for group in candidates:
        state = group["_branch_state"]
        targets = [str(eid) for eid in group["event_ids"] if str(eid) in target_ranks]
        if not targets:
            continue
        target = min(targets, key=target_ranks.__getitem__)
        scores = state["step_scores"]
        scores[step.step_id] = _step_score(candidate_events[target], target_ranks[target], 1.25)
        state["score"] = path_score(scores)
        state["matched_steps"] = len(scores)
        state["score_policy"] = BRANCH_SCORE_POLICY

    ranked = _ranked_groups(expanded)
    selected = ranked[:width]
    selected_ids = {id(group) for group in selected}
    kept = [
        group
        for group in expanded
        if id(group) in selected_ids or not isinstance(group.get("_branch_state"), Mapping)
    ]
    for group in selected:
        group["branch_ranking"] = _ranking_metadata(group["_branch_state"])
    output = _rebuild(kept, result)
    return output, {
        "candidate_branches": len(candidates),
        "retained_branches": len(selected),
        "pruned_branches": len(candidates) - len(selected),
        "beam_width": width,
        "best_score": round(ranked[0]["_branch_state"]["score"], 6),
        "ranking_basis": "extended_prebound_event_evidence",
    }


def _rebuild(groups: list[dict[str, Any]], original: Mapping[str, Any]) -> dict[str, Any]:
    step_prefix = str(groups[0].get("group_id", "S")).split(".", 1)[0] if groups else "S"
    for i, group in enumerate(groups):
        group["group_id"] = f"{step_prefix}.{i}"
    meta = {
        key: deepcopy(original[key])
        for key in ("scope_time_range", "scope_people", "coverage")
        if key in original
    }
    return evidence_set.rebuild(groups, meta)


def branch_states_compatible(
    left: Mapping[str, Any] | None,
    right: Mapping[str, Any] | None,
) -> bool:
    """Return whether two branch states agree on shared step bindings."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return True
    left_bindings = left.get("bindings", {})
    right_bindings = right.get("bindings", {})
    if not isinstance(left_bindings, Mapping) or not isinstance(right_bindings, Mapping):
        return True
    return all(
        str(key) not in right_bindings or str(right_bindings[str(key)]) == str(value)
        for key, value in left_bindings.items()
    )


def merge_dependency_branch_states(result: dict[str, Any]) -> None:
    """Merge compatible dependency bindings and scores into a constrained result."""
    for group in result.get("groups", ()):
        additional = group.pop("_dependency_branch_states", ())
        state = group.get("_branch_state")
        if not isinstance(state, Mapping) or not additional:
            continue
        merged = deepcopy(dict(state))
        bindings = merged.setdefault("bindings", {})
        step_scores = merged.setdefault("step_scores", {})
        for candidate in additional:
            if not isinstance(candidate, Mapping) or not branch_states_compatible(
                merged, candidate
            ):
                continue
            bindings.update(candidate.get("bindings", {}))
            step_scores.update(deepcopy(candidate.get("step_scores", {})))
        if step_scores:
            merged["score"] = path_score(step_scores)
            merged["matched_steps"] = len(step_scores)
        merged["score_policy"] = BRANCH_SCORE_POLICY
        group["_branch_state"] = merged
        group["branch_ranking"] = _ranking_metadata(merged)
