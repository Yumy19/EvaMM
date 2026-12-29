"""Unified evaluation infrastructure: index preparation, selection, checkpoints, resume, and scoring."""

from __future__ import annotations

import argparse
import hashlib
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from evamm.common.utils import (
    DEFAULT_API_BASE_URL,
    DEFAULT_MODEL,
    read_json,
    write_json,
)
from evamm.retrieval.config import (
    AGENT_DEFAULTS,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    EMBEDDING_IMAGE_MAX_SIDE,
    EMBEDDING_INSTRUCTION,
)

if TYPE_CHECKING:
    from evamm.retrieval.encoder import LocalQwenVLEmbedder

EVALUATION_VERSION = "evamm-search-v1"


# Common CLI options and configuration serialization


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def add_common_arguments(parser: argparse.ArgumentParser, benchmark: str) -> None:
    dataset = "videomme" if benchmark == "videomme" else "egolife"
    data_dir = "Video-MME-prepared" if dataset == "videomme" else "EgoLife"
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            os.getenv(f"EVAMM_{dataset.upper()}_DIR") or Path.cwd() / "data" / data_dir
        ).expanduser(),
        help="Prepared dataset directory (default: %(default)s).",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        default=Path.cwd() / "outputs" / dataset,
        help=(
            "Directory containing memory/ and indexes/"
            if dataset == "videomme"
            else "Directory containing wearer folders such as A1_JAKE/"
        )
        + " (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.cwd() / "outputs" / benchmark / "evaluation",
        help="Directory for results.json and optional traces (default: %(default)s).",
    )
    parser.add_argument(
        "--embedding-model",
        type=Path,
        default=DEFAULT_EMBEDDING_MODEL,
        help="Embedding model ID or local directory.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("EVAMM_MODEL") or DEFAULT_MODEL,
        help="Model name served by the API.",
    )
    parser.add_argument(
        "--api-base-url",
        default=os.getenv("OPENAI_BASE_URL") or DEFAULT_API_BASE_URL,
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument("--device", default="cuda:0", help="Embedding device (default: cuda:0).")
    parser.add_argument(
        "--workers", type=positive_int, default=8, help="Concurrent questions (default: 8)."
    )
    parser.set_defaults(**AGENT_DEFAULTS)
    parser.add_argument("--ids", nargs="+", help="Question IDs separated by spaces or commas.")
    parser.add_argument(
        "--limit", type=positive_int, help="Take the first N selected questions in benchmark order."
    )
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted evaluation.")
    parser.add_argument(
        "--save-traces", action="store_true", help="Save per-question agent traces."
    )


def select_questions(rows: list[dict], ids: list[str] | None, limit: int | None) -> list[dict]:
    """Keep questions in benchmark order, even when IDs are supplied out of order."""
    if ids:
        wanted = {item.strip() for value in ids for item in value.split(",") if item.strip()}
        rows = [row for row in rows if str(row["ID"]) in wanted]
        missing = wanted - {str(row["ID"]) for row in rows}
        if missing:
            raise SystemExit(f"Unknown question IDs: {sorted(missing)}")
    if not rows:
        raise SystemExit("No questions selected")
    rows = rows[:limit]
    if len({str(row["ID"]) for row in rows}) != len(rows):
        raise SystemExit("Question IDs must be unique")
    return rows


def prepare_results(args: argparse.Namespace) -> Path:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "results.json"
    if path.exists() and not args.resume:
        raise FileExistsError(f"{path} already exists. Use --resume or a new --output-dir.")
    return path


def evaluation_config(options: Mapping[str, Any]) -> dict[str, Any]:
    """Identify the endpoint for resume without storing its URL in results."""
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in options.items()
        if key not in {"resume", "api_base_url"}
    }
    config["api_base_url_sha256"] = hashlib.sha256(options["api_base_url"].encode()).hexdigest()
    return config


# Index preparation and retrieval resource loading


def create_embedder(
    args: argparse.Namespace,
) -> LocalQwenVLEmbedder:
    """Load the encoder for index construction or question answering."""
    from evamm.retrieval.encoder import LocalQwenVLEmbedder

    return LocalQwenVLEmbedder(
        str(args.embedding_model),
        instruction=EMBEDDING_INSTRUCTION,
        dimensions=EMBEDDING_DIM,
        device=args.device,
        image_max_side=EMBEDDING_IMAGE_MAX_SIDE,
    )


def locked_text_encoder(embedder: Any) -> tuple[threading.Lock, Callable[[str], Any]]:
    """Create a thread-safe text encoding callable sharing one lock with ``embedder``."""
    lock = threading.Lock()

    def encode_text(text: str) -> Any:
        with lock:
            return embedder.encode_text(text)

    return lock, encode_text


def egolife_paths(memory_dir: Path, subject: str) -> tuple[Path, Path, Path]:
    directory = memory_dir / subject
    indexes = directory / "indexes"
    return directory / "memory/all_days/memory.json", indexes / "embedding.json", indexes / "frames"


def ensure_egolife_indexes(
    args: argparse.Namespace,
    paths: Mapping[str, tuple[Path, Path, Path]],
) -> LocalQwenVLEmbedder:
    """Prepare text and frame indexes with the encoder used for evaluation."""
    from evamm.common.video import OpenCvFrameDecoder
    from evamm.retrieval.frame_index import EGOLIFE_DAYS, build_subject_frame_index
    from evamm.retrieval.index import ensure_text_index

    encoder = create_embedder(args)
    decoder = OpenCvFrameDecoder()
    for subject, (memory, index, frames) in paths.items():
        ensure_text_index(
            memory,
            output=index,
            embedding_model=args.embedding_model,
            embedder=encoder,
        )
        build_subject_frame_index(
            subject=subject,
            days=EGOLIFE_DAYS,
            data_dir=args.data_dir,
            target_dir=frames,
            encoder=encoder,
            decoder=decoder,
        )
    return encoder


# Checkpoints, resume, scoring, and result formatting


def resume_records(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Reuse processed results only when the experiment and selection match."""
    if not path.exists():
        return {}
    previous = read_json(path)
    ids = {str(row["ID"]) for row in rows}
    records = previous["records"]
    recorded_ids = {record["id"] for record in records}

    def settings(options):
        return {key: value for key, value in options.items() if key != "workers"}

    if (
        previous.get("evaluation_version") != EVALUATION_VERSION
        or settings(config) != settings(previous["config"])
        or provenance != previous["provenance"]
        or previous.get("summary", {}).get("selected") != len(rows)
        or len(recorded_ids) != len(records)
        or not recorded_ids <= ids
    ):
        raise ValueError(
            f"Cannot resume {path}: evaluation settings, inputs or question selection "
            "do not match. Use the original experiment or choose a new output path."
        )
    return {record["id"]: record for record in records}


def accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Count every processed question in the denominator, including failures."""
    correct = sum(row.get("passed") is True for row in records)
    scored = len(records)
    return {
        "correct": correct,
        "scored": scored,
        "percent": round(100 * correct / scored, 2) if scored else None,
    }


def evaluation_payload(
    rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, dict[str, Any]],
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    current = [records[str(row["ID"])] for row in rows if str(row["ID"]) in records]
    answered = sum(row["status"] == "complete" for row in current)
    scored = len(current)
    return {
        "accuracy": accuracy(current),
        "schema_version": "1.1",
        "evaluation_version": EVALUATION_VERSION,
        "summary": {
            "selected": len(rows),
            "processed": scored,
            "pending": len(rows) - scored,
            "answered": answered,
            "failed": scored - answered,
        },
        "config": config,
        "provenance": provenance,
        "records": current,
    }


def save_evaluation(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    records: Mapping[str, dict[str, Any]],
    config: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    payload = evaluation_payload(rows, records, config, provenance)
    write_json(path, payload)
    return payload


def format_outcome(record: Mapping[str, Any]) -> str:
    if record["status"] == "complete":
        return "PASS" if record["passed"] else "FAIL"
    return f"ERROR [{record['status']}] {record.get('error', '')}".rstrip()


def compact_record(record: Mapping[str, Any]) -> dict[str, Any]:
    score = record.get("answer_score", {})
    result = {key: record[key] for key in ("id", "question", "status", "choices", "expected")}
    result.update(
        predicted=score.get("choice"),
        passed=score.get("passed"),
        usage=record.get("usage", {}),
        timing=record["timings_seconds"],
    )
    for key in (
        "type",
        "domain",
        "sub_category",
        "evidence",
        "tool_history",
        "evidence_note_recent",
        "error",
        "retrieval_errors",
        "successful_retrieval_calls",
        "tool_errors",
    ):
        if key in record:
            result[key] = record[key]
    return result
