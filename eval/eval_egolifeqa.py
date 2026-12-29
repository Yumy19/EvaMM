#!/usr/bin/env python3
"""Evaluate EgoLifeQA on the A1_JAKE memory."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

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
from evamm.retrieval.config import (
    BEAM_WIDTH,
    CANDIDATE_OPTIONS,
    CURRENT_IMAGE_MAX_SIDE,
    FRAME_MAX_SIDES,
    FRAMES_PER_EVENT,
    MAX_INPUT_IMAGES,
    MAX_SEARCH_NODES,
    PATH_TOP_K,
    RETRIEVAL_OPTIONS,
    TokenCounter,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "egolifeqa")
    parser.add_argument(
        "--qa", type=Path, help="Defaults to EgoLifeQA/EgoLifeQA_A1_JAKE.json under --data-dir."
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    import faiss

    from evamm.retrieval.agent import MAX_ROUNDS, evaluate, system_prompt_sha256
    from evamm.retrieval.evidence import EvidenceNoteRecentBuilder
    from evamm.retrieval.frame_index import FrameIndex
    from evamm.retrieval.index import load_text_index
    from evamm.retrieval.tools import RETRIEVAL_TOOLS, available_tools
    from evamm.retrieval.vectors import prepare_vector_resources

    args.qa = args.qa or args.data_dir / "EgoLifeQA/EgoLifeQA_A1_JAKE.json"
    results_path = prepare_results(args)
    paths = {"A1_JAKE": egolife_paths(args.memory_dir, "A1_JAKE")}
    memory_path, index_path, frame_dir = paths["A1_JAKE"]
    started = time.monotonic()

    def startup(message: str) -> None:
        print(f"[startup] {message}; elapsed={time.monotonic() - started:.1f}s", flush=True)

    memory = read_json(memory_path)
    rows = read_json(args.qa)
    scope = memory.get("scope", {})
    if scope.get("time_axis") != "day_relative":
        raise SystemExit("EgoLifeQA requires day_relative memory")
    selected = select_questions(rows, args.ids, args.limit)
    startup(f"memory and {len(selected)} questions loaded")

    embedder = ensure_egolife_indexes(args, paths)
    frame_index = FrameIndex.load(frame_dir, embedding_model=args.embedding_model)
    subject = frame_index.meta.get("stream_id")
    if not subject or not str(memory.get("scope_id", "")).startswith(subject + "_"):
        raise SystemExit("Frame index and memory subjects differ")
    qa_subject = args.qa.stem.removeprefix("EgoLifeQA_")
    if qa_subject in ALL_SUBJECTS and qa_subject != subject:
        raise SystemExit("EgoLifeQA file and frame index subjects differ")
    unsupported = {
        str(row["query_time"]["date"]).upper() for row in selected
    } - frame_index.indexed_days
    if unsupported:
        raise SystemExit(f"Frame index does not cover query days: {sorted(unsupported)}")
    config = evaluation_config(vars(args))
    config.update(
        retrieval_mode="search",
        max_retrieval_rounds=MAX_ROUNDS,
        historical_image_policy="visual_age_" + "_".join(map(str, (*FRAME_MAX_SIDES, 0))),
        current_image_max_side=CURRENT_IMAGE_MAX_SIDE,
        current_call_image_budget=MAX_INPUT_IMAGES,
        path_top_k=PATH_TOP_K,
        path_candidate_beam=BEAM_WIDTH,
        visual_top_k_per_event=FRAMES_PER_EVENT,
        max_search_nodes=MAX_SEARCH_NODES,
        retrieval=RETRIEVAL_OPTIONS,
        per_call_candidates=CANDIDATE_OPTIONS,
    )
    provenance = {
        "prompt_sha256": system_prompt_sha256(),
        "memory_sha256": file_sha256(memory_path),
        "index_sha256": file_sha256(index_path),
        "frame_meta_sha256": file_sha256(frame_dir / "meta.json"),
        "qa_sha256": file_sha256(args.qa),
        "tools": available_tools(include_final=True),
        "retrieval_operations": RETRIEVAL_TOOLS,
    }
    records = resume_records(results_path, selected, config, provenance) if args.resume else {}

    pending = [row for row in selected if str(row["ID"]) not in records]
    if not pending:
        print("All EgoLifeQA questions are already evaluated.", flush=True)
        return
    index = load_text_index(index_path, memory, provenance["memory_sha256"], args.embedding_model)
    startup("frame and text indexes verified")

    faiss.omp_set_num_threads(1)
    resources = prepare_vector_resources(
        memory,
        index,
        timing_callback=lambda label, seconds: print(
            f"[prepare] {label}: {seconds:.2f}s", flush=True
        ),
    )
    memory = resources.memory
    recent_builder = EvidenceNoteRecentBuilder(memory)
    del index
    token_counter = TokenCounter() if args.save_traces else None
    embedding_lock, frame_encode_text = locked_text_encoder(embedder)

    startup("shared query/frame encoder ready")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                evaluate,
                row,
                args=args,
                memory=memory,
                resources=resources,
                embedder=embedder,
                embedding_lock=embedding_lock,
                frame_index=frame_index,
                frame_encode_text=frame_encode_text,
                token_counter=token_counter,
                recent_builder=recent_builder,
            )
            for row in pending
        ]
        for future in as_completed(futures):
            record = compact_record(future.result())
            records[record["id"]] = record
            payload = save_evaluation(results_path, selected, records, config, provenance)
            outcome = format_outcome(record)
            print(
                f"[{len(records)}/{len(selected)}] {record['id']} {outcome} total={record['timing']['total']}s",
                flush=True,
            )
    print(
        json.dumps(
            {"accuracy": payload["accuracy"], "summary": payload["summary"]}, ensure_ascii=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(parse_args())
