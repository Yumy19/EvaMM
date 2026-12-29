"""Decode and label the full video frames selected by the Evidence Ledger."""

from __future__ import annotations

import base64
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evamm.common.video import EvidenceMaterializer, MaterializedFrame, resize_model_jpeg

from .config import CURRENT_IMAGE_MAX_SIDE
from .evidence import time_sort_key
from .presentation import format_time

logger = logging.getLogger(__name__)


def _decode_frames(
    materializer: EvidenceMaterializer, pointers: Sequence[str]
) -> list[MaterializedFrame]:
    """Batch by video, retrying individual frames when a batch fails."""
    try:
        return materializer.materialize_many(pointers)
    except Exception:
        frames = []
        for pointer in pointers:
            try:
                frames.extend(materializer.materialize_many([pointer]))
            except Exception as exc:
                logger.warning("Unable to materialize retrieved frame %s: %s", pointer, exc)
        return frames


def prepare_frame_blocks(
    bundle: Mapping[str, Any],
    data_dir: Path,
    materializer: EvidenceMaterializer | None = None,
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Return each retained frame's trace metadata and multimodal content in time order."""
    sizes = bundle["_visual_frame_sizes"]
    if not sizes:
        return {}

    occurrences = {}
    refs = {}
    for item in bundle["visual_occurrences"]:
        pointer = item["raw_ptr"]
        if pointer in sizes:
            occurrences.setdefault(pointer, item)
            refs.setdefault(pointer, []).append(f"{item['id']}:EVIDENCE")

    frames = _decode_frames(materializer or EvidenceMaterializer(data_dir), list(occurrences))
    frames.sort(key=lambda f: (time_sort_key(occurrences[f.frame_id]["capture_time"]), f.frame_id))
    event_labels = bundle["_event_labels"]
    shown_evidence_note_context = set()
    blocks = {}
    for frame in frames:
        pointer = frame.frame_id
        item = occurrences[pointer]
        timestamp = item["capture_time"]
        frame_label = bundle["_frame_labels"][pointer]
        label = f"{frame_label} | {format_time(timestamp)}"
        context = item["frame_event_context"][pointer]
        event_ids = [event["id"] for event in context]
        related = [event_labels[eid] for eid in event_ids if eid in event_labels]
        if related:
            label += " | Events " + ", ".join(related)
        notes = item.get("frame_evidence_note_context", {}).get(pointer, [])
        for evidence_note in notes:
            if evidence_note["id"] in shown_evidence_note_context:
                label += " | EvidenceNote " + str(evidence_note["id"])
            else:
                shown_evidence_note_context.add(evidence_note["id"])
                basis = evidence_note["match"]
                if basis == "nearest":
                    basis += f", {evidence_note['distance_seconds']:.3f}s from frame"
                label += (
                    f"\nEvidenceNote {evidence_note['id']} | "
                    f"{evidence_note['start_time']}/{evidence_note['end_time']} | "
                    f"{basis}: {evidence_note['text']}"
                )

        max_side = sizes[pointer]
        jpeg = resize_model_jpeg(frame.jpeg, max_side, quality=76)
        image = {
            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
            "detail": "high",
        }
        metadata = {
            "frame_id": pointer,
            "citation": frame_label,
            "timestamp": frame.timestamp,
            "public_time": timestamp,
            "bbox": None,
            "crop_available": False,
            "visual_refs": refs[pointer],
            "source_event_ids": event_ids,
            "event_context": context,
            "evidence_note_context": notes,
            "source_branch_ids": [],
            "provenance": item["evidence_kind"],
            "image_mode": "bounded_raw",
            "overview_max_side": max_side,
            "raw_max_side": max_side,
            "historical_image": max_side < CURRENT_IMAGE_MAX_SIDE,
            "visual_age": bundle["_visual_frame_ages"][pointer],
            "image_count": 1,
        }
        blocks[pointer] = (
            metadata,
            [
                {"type": "text", "text": label},
                {"type": "image_url", "image_url": image},
            ],
        )
    return blocks
