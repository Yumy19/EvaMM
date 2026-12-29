"""Shared evidence with stable Event labels and per-result candidate branches."""

from __future__ import annotations

from copy import deepcopy

from .evidence import evidence_note_time_fields, project_evidence, time_sort_key
from .presentation import event_block, path_lines

PRESENTATION_POLICY = "full_event_history"


class AgentEvidenceLedger:
    def __init__(self):
        self.events, self.evidence_note, self.visuals = {}, {}, {}
        self.labels, self.visual_labels = {}, {}
        self.frame_labels = {}
        self.calls, self.last_seen = [], {}
        self.current_events, self.selected_events = set(), set()
        self.visible_events = set()
        self.visible_event_rows = {}
        self.search_paths = {}

    def add(self, ref, name, arguments, bundle):
        for path in bundle.get("_search_paths", []):
            self.search_paths[path["id"]] = {
                **deepcopy(path),
                "round": len(self.calls),
                "search_ref": ref,
            }
        view = project_evidence(bundle)
        self.current_events = {e["id"] for e in view["events"]}
        self.selected_events = set(bundle.get("_agent_selected_event_ids", []))
        for event in view["events"]:
            eid = event["id"]
            self.labels.setdefault(eid, f"Event{len(self.labels) + 1}")
            self.events[eid] = {**self.events.get(eid, {}), **event}
            self.last_seen[eid] = len(self.calls)
        for evidence_note in view["evidence_note"]:
            fid = evidence_note["id"]
            self.evidence_note[fid] = evidence_note
        for visual in view["visual_occurrences"]:
            visual_id = visual["id"]
            self.visual_labels.setdefault(visual_id, f"V{len(self.visual_labels) + 1}")
            self.visuals[visual_id] = visual
        self.calls.append(
            {
                "ref": ref,
                "tool": name,
                "arguments": deepcopy(arguments),
                "events": [e["id"] for e in view["events"]],
                "evidence_note": [f["id"] for f in view["evidence_note"]],
                "selected_anchor_ids": sorted(self.selected_events),
                "visuals": [v["id"] for v in view["visual_occurrences"]],
                "associations": [
                    {"event_id": edge["target_id"], "anchor_id": edge["anchor_id"]}
                    for path in bundle.get("_search_paths", [])
                    for edge in path["relations"]
                    if edge.get("target_id")
                    and edge.get("anchor_id")
                    and not edge.get("anchor_frame_label")
                ],
                "insufficient": bool(bundle.get("evidence_insufficient")),
            }
        )
        return self.present()

    def dependency_anchors(self):
        """Follow the current selection through earlier result-to-anchor links."""
        needed = set(self.selected_events)
        protected = set(needed)
        for call in reversed(self.calls[:-1]):
            targets = needed.intersection(call["events"])
            if not targets:
                continue
            upstream, linked = set(), set()
            by_target = {}
            for link in call["associations"]:
                by_target.setdefault(link.get("event_id"), set()).add(link.get("anchor_id"))
            pending = list(targets | upstream)
            while pending:
                target = pending.pop()
                if target in by_target:
                    linked.add(target)
                    added = by_target[target] - upstream
                    upstream.update(added)
                    pending.extend(added)
            # Explicit selections cover dependent searches without per-target links.
            if targets - linked - set(call["selected_anchor_ids"]):
                upstream.update(call["selected_anchor_ids"])
            upstream.intersection_update(self.events)
            protected.update(upstream)
            needed.update(upstream)
        return protected

    def present(self):
        events = [dict(event, evidence_note=[]) for event in self.events.values()]
        self.visible_event_rows = {event["id"]: event for event in events}
        self.visible_events = set(self.visible_event_rows)
        evidence_note = []
        for note in self.evidence_note.values():
            event = self.visible_event_rows.get(note.get("event_id"))
            if event is not None:
                event["evidence_note"].append(note)
                evidence_note.append(note)
        visible = {
            "type": "EvidenceSet",
            "events": events,
            "evidence_note": evidence_note,
            "visual_occurrences": list(self.visuals.values()),
            "groups": [],
            "_event_labels": dict(self.labels),
            "allocation_policy": PRESENTATION_POLICY,
        }
        diagnostics = {
            "presentation_policy": PRESENTATION_POLICY,
            "tool_results": len(self.calls),
            "current_result_event_ids": sorted(self.current_events),
            "selected_anchor_event_ids": sorted(self.selected_events),
        }
        return visible, diagnostics

    def render(self, visible, *, runtime):
        def names(ids, labels):
            def label(value):
                value = str(value)
                return labels.get(value, self.visual_labels.get(value, value))

            return ", ".join(label(value) for value in dict.fromkeys(ids)) or "(none)"

        lines = ["# Evidence", "## Search results"]
        for call in self.calls:
            frames = ", ".join(call.get("frame_labels", []))
            returned = names(call["events"], self.labels) if call["events"] else ""
            if frames:
                returned += ("; " if returned else "") + frames
            elif not returned:
                returned = "visuals" if call["visuals"] else "(none)"
            search = f"Search {call['ref'][1:]}"
            if len(call["arguments"].get("nodes", [])) > 1:
                by_node = {}
                for path in self.search_paths.values():
                    if path.get("search_ref") != call["ref"]:
                        continue
                    for node, eid in path["bindings"].items():
                        if eid in call["events"]:
                            by_node.setdefault(node, {})[self.labels[eid]] = None
                    frame = self.frame_labels.get(path.get("frame_raw_ptr"))
                    if frame and frame in call.get("frame_labels", []):
                        for node in path["nodes"]:
                            if node["type"] == "visual":
                                by_node.setdefault(node["id"], {})[frame] = None
                if by_node:
                    lines.append(
                        search
                        + " → "
                        + "; ".join(
                            f"Node {node[1:]}: " + ", ".join(labels)
                            for node, labels in sorted(by_node.items())
                        )
                    )
                    attributed = {label for labels in by_node.values() for label in labels}
                    remaining = [
                        label
                        for label in returned.replace("; ", ", ").split(", ")
                        if label and label not in attributed
                    ]
                    if remaining:
                        lines.append(search + " · Other returned evidence: " + ", ".join(remaining))
                else:
                    lines.append(search + " → " + returned)
            else:
                lines.append(search + " → " + returned)
            associations = set()
            for link in call["associations"]:
                eid, aid = str(link.get("event_id", "")), str(link.get("anchor_id", ""))
                if eid in self.labels and aid in self.labels and eid != aid:
                    associations.add(f"{self.labels[aid]} → {self.labels[eid]}")
            lines.extend(sorted(associations))
        if self.search_paths:
            lines.extend(path_lines(self))
        lines.append("## Events")
        rendered = set()
        for event in visible["events"]:
            lines.append(
                event_block(event, self.labels[event["id"]], query_time=runtime["reference_time"])
            )
            details = []
            for evidence_note in sorted(
                event["evidence_note"],
                key=lambda f: (
                    time_sort_key(evidence_note_time_fields(f).get("evidence_start_time")),
                    f["id"],
                ),
            ):
                if evidence_note["id"] in rendered:
                    continue
                details.append("- " + evidence_note["text"])
                rendered.add(evidence_note["id"])
            if details:
                lines.append("\n".join(details))
        return "\n\n".join(lines)
