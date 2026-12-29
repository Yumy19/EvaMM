#!/usr/bin/env python3
"""Evaluate Ego-R1 Bench across the six EgoLife wearers."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evamm.common.utils import ALL_SUBJECTS, file_sha256, read_json
from evamm.evaluation import (
    add_common_arguments,
    compact_record,
    egolife_paths,
    ensure_egolife_indexes,
    evaluation_config,
    format_outcome,
    locked_text_encoder,
    prepare_results,
    resume_records,
    save_evaluation,
    select_questions,
)
from evamm.retrieval.config import TokenCounter


def load_questions(
    bench_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    questions: dict[str, list[dict[str, Any]]] = {}
    source_hashes: dict[str, str] = {}
    for subject in ALL_SUBJECTS:
        items: list[dict[str, Any]] = []
        for split in ("manual", "gemini"):
            path = bench_dir / f"{split}-benchmark" / f"{subject}.json"
            raw = path.read_bytes()
            source_hashes[str(path)] = hashlib.sha256(raw).hexdigest()
            source = json.loads(raw)
            if len(source) != 25:
                raise ValueError(f"Expected 25 questions in {path}, got {len(source)}")
            for row in source:
                row = dict(row)
                original_id = str(row["ID"])
                row["ID"] = f"{subject}__{split}__{original_id}"
                row["_subject"] = subject
                row["_split"] = split
                row["_original_id"] = original_id
                row["_original_question"] = row["question"]
                row["_original_query_time"] = dict(row["query_time"])
                raw_time = str(row["query_time"]["time"])
                clocks = [part[:8].zfill(8) for part in raw_time.split("-")]
                if any(not re.fullmatch(r"\d{8}", part) for part in clocks):
                    raise ValueError(f"Invalid query time in {row['ID']}: {raw_time}")
                row["query_time"] = {**row["query_time"], "time": max(clocks, key=int)}
                if row.get("trigger"):
                    row["question"] = (
                        f"Current context: {row['trigger']}\n\nQuestion: {row['question']}"
                    )
                items.append(row)
        questions[subject] = items
    # Interleave wearers in benchmark order before applying --limit.
    rows = [row for group in zip(*questions.values(), strict=True) for row in group]
    return rows, source_hashes


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "egor1")
    parser.add_argument(
        "--bench-dir",
        help="Ego-R1 question directory.",
        type=Path,
        default=Path(os.getenv("EVAMM_EGOR1_DIR") or Path.cwd() / "data/Ego-R1-Bench").expanduser(),
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    import faiss

    from evamm.retrieval.agent import evaluate, system_prompt_sha256
    from evamm.retrieval.evidence import EvidenceNoteRecentBuilder
    from evamm.retrieval.frame_index import FrameIndex
    from evamm.retrieval.index import load_text_index
    from evamm.retrieval.vectors import PreparedVectorResources, prepare_vector_resources

    results_path = prepare_results(args)
    rows, source_hashes = load_questions(args.bench_dir)
    rows = select_questions(rows, args.ids, args.limit)
    subjects = {row["_subject"] for row in rows}
    paths = {s: egolife_paths(args.memory_dir, s) for s in ALL_SUBJECTS if s in subjects}
    embedder = ensure_egolife_indexes(args, paths)
    config = evaluation_config(
        {
            "workers": args.workers,
            "save_traces": args.save_traces,
            "model": args.model,
            "data_dir": str(args.data_dir),
            "embedding_model": str(args.embedding_model),
            "prompt_sha256": system_prompt_sha256(),
            "api_base_url": args.api_base_url,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "retrieval_mode": "search",
            "source_qa_sha256": source_hashes,
            "memory_sha256": {subject: file_sha256(paths[subject][0]) for subject in paths},
            "query_time_policy": "range end; truncate anomalous ninth digit",
            "trigger_policy": "include as current context",
        }
    )
    if args.ids or args.limit:
        config["question_ids"] = [row["ID"] for row in rows]
    provenance = {
        subject: {
            "memory": str(memory_path),
            "memory_sha256": config["memory_sha256"][subject],
            "index": str(index_path),
            "index_sha256": file_sha256(index_path),
            "frame_index": str(frame_path),
            "frame_meta_sha256": file_sha256(frame_path / "meta.json"),
        }
        for subject, (memory_path, index_path, frame_path) in paths.items()
    }
    records = resume_records(results_path, rows, config, provenance) if args.resume else {}

    if len(records) == len(rows):
        save_evaluation(results_path, rows, records, config, provenance)
        print("All Ego-R1 questions are already evaluated.", flush=True)
        return

    token_counter = TokenCounter() if args.save_traces else None
    embedding_lock, frame_encode_text = locked_text_encoder(embedder)

    faiss.omp_set_num_threads(1)

    def prepare_subject(
        subject: str,
    ) -> tuple[PreparedVectorResources, FrameIndex, EvidenceNoteRecentBuilder]:
        memory_path, index_path, frame_path = paths[subject]
        memory = read_json(memory_path)
        if not str(memory.get("scope_id", "")).startswith(subject + "_"):
            raise ValueError(f"{subject}: memory scope does not match subject")
        recent = EvidenceNoteRecentBuilder(memory)
        frames = FrameIndex.load(frame_path, embedding_model=args.embedding_model)
        if frames.meta.get("stream_id") != subject:
            raise ValueError(f"{subject}: frame index belongs to {frames.meta.get('stream_id')}")
        index = load_text_index(
            index_path, memory, provenance[subject]["memory_sha256"], args.embedding_model
        )
        resources = prepare_vector_resources(memory, index)
        print(f"{subject}: memory and frame resources ready", flush=True)
        return resources, frames, recent

    def run_question(
        row: dict[str, Any],
        resources: PreparedVectorResources,
        frames: FrameIndex,
        recent: EvidenceNoteRecentBuilder,
    ) -> dict[str, Any]:
        result = evaluate(
            row,
            args=args,
            memory=resources.memory,
            resources=resources,
            embedder=embedder,
            embedding_lock=embedding_lock,
            frame_index=frames,
            frame_encode_text=frame_encode_text,
            token_counter=token_counter,
            recent_builder=recent,
        )
        record = compact_record(result)
        record.update(
            subject_id=row["_subject"],
            split=row["_split"],
            original_id=row["_original_id"],
            original_question=row["_original_question"],
            original_query_time=row["_original_query_time"],
        )
        return record

    futures = []
    print(
        f"Ego-R1 evaluation ready: {len(rows)} questions, workers={args.workers}; completed={len(records)}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for subject in paths:
            pending = [
                row for row in rows if row["_subject"] == subject and row["ID"] not in records
            ]
            if not pending:
                continue
            resources, frames, recent = prepare_subject(subject)
            futures.extend(
                pool.submit(run_question, row, resources, frames, recent) for row in pending
            )
        for future in as_completed(futures):
            record = future.result()
            records[record["id"]] = record
            save_evaluation(results_path, rows, records, config, provenance)
            outcome = format_outcome(record)
            print(f"[{len(records)}/{len(rows)}] {record['id']} {outcome}", flush=True)

    print("Ego-R1 evaluation finished.", flush=True)


if __name__ == "__main__":
    main(parse_args())
