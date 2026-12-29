#!/usr/bin/env python3
"""Build per-video indexes and evaluate Video-MME Long."""

from __future__ import annotations

import argparse
import io
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evamm.common.utils import file_sha256, frame_locator, read_json, write_json
from evamm.common.video import EvidenceMaterializer, video_duration_seconds
from evamm.evaluation import (
    add_common_arguments,
    compact_record,
    create_embedder,
    evaluation_config,
    locked_text_encoder,
    prepare_results,
    resume_records,
    save_evaluation,
    select_questions,
)
from evamm.retrieval.config import (
    FRAME_MAX_SIDES,
    INDEX_BATCH_SIZE,
    TokenCounter,
    video_presentation,
)

FRAME_FPS = 2


def build_frame_vectors(
    folder: Path,
    metadata: dict[str, Any],
    data_dir: Path,
    embedder: Any,
) -> None:
    import numpy as np
    from PIL import Image

    frames = metadata["frames"]
    materializer = EvidenceMaterializer(data_dir)
    vectors = []
    for start in range(0, len(frames), INDEX_BATCH_SIZE):
        batch = frames[start : start + INDEX_BATCH_SIZE]
        raw = materializer.materialize_many([frame["raw_ptr"] for frame in batch])
        images = [Image.open(io.BytesIO(frame.jpeg)).convert("RGB") for frame in raw]
        try:
            vectors.extend(embedder.encode_images(images, batch_size=INDEX_BATCH_SIZE))
        finally:
            for image in images:
                image.close()
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "vectors.pending.npy"
    np.save(temp, np.asarray(vectors, dtype=np.float16))
    temp.replace(folder / "vectors.npy")
    rows = folder / "frames.pending.jsonl"
    with rows.open("w", encoding="utf-8") as stream:
        for frame in frames:
            stream.write(json.dumps(frame, ensure_ascii=False) + "\n")
    rows.replace(folder / "frames.jsonl")
    write_json(folder / "meta.json", {k: v for k, v in metadata.items() if k != "frames"})


def source_frames(video: str, data_dir: Path) -> list[dict[str, Any]]:
    from evamm.retrieval.frame_index import frame_row

    relative_video = f"videos/data/{video}.mp4"
    duration = video_duration_seconds(data_dir / relative_video)
    if duration is None or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Cannot determine source video duration: {video}")
    frames = []
    for row_id in range(math.ceil(duration * FRAME_FPS)):
        timestamp = row_id / FRAME_FPS
        pointer = frame_locator(relative_video, timestamp)
        frames.append(frame_row(row_id, pointer, str(timestamp), timestamp, video, None))
    return frames


def frame_metadata(
    video_id: str,
    data_dir: Path,
    embedder: Any,
) -> dict[str, Any]:
    from evamm.retrieval.frame_index import INDEX_VERSION

    frames = source_frames(video_id, data_dir)
    video_path = data_dir / "videos/data" / f"{video_id}.mp4"
    video_stat = video_path.stat()
    encoder = json.loads(json.dumps(embedder.signature()))
    return {
        "index_version": INDEX_VERSION,
        "time_axis": "video_relative",
        "day": None,
        "timezone": "+00:00",
        "fps": FRAME_FPS,
        "stream_id": video_id,
        "encoder": encoder,
        "embedding_dim": encoder["dimensions"],
        "frames": frames,
        "pixel_source": "original_video",
        "video_size": video_stat.st_size,
        "video_mtime_ns": video_stat.st_mtime_ns,
    }


def prepare_video_indexes(
    video_id: str,
    args: argparse.Namespace,
    embedder: Any,
) -> tuple[Path, Path]:
    from evamm.retrieval.frame_index import FrameIndex
    from evamm.retrieval.index import ensure_text_index

    folder = args.memory_dir / "indexes" / video_id
    text_path = ensure_text_index(
        args.memory_dir / "memory" / video_id / "memory.json",
        output=folder / "embedding.json",
        embedding_model=args.embedding_model,
        embedder=embedder,
    )
    metadata = frame_metadata(video_id, args.data_dir, embedder)
    frames = folder / "frames"
    if not FrameIndex.reusable(frames, metadata):
        build_frame_vectors(frames, metadata, args.data_dir, embedder)
    return text_path, frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser, "videomme")
    parser.add_argument("--qa", type=Path, help="Defaults to videomme/test.json under --data-dir.")
    return parser.parse_args(argv)


@video_presentation()
def main(args: argparse.Namespace) -> None:
    import faiss

    from evamm.retrieval.agent import evaluate, system_prompt_sha256
    from evamm.retrieval.evidence import EvidenceNoteRecentBuilder
    from evamm.retrieval.frame_index import FrameIndex
    from evamm.retrieval.index import load_text_index
    from evamm.retrieval.vectors import prepare_vector_resources

    if args.qa is None:
        args.qa = args.data_dir / "videomme/test.json"
    all_rows = read_json(args.qa)
    rows = select_questions(
        [row for row in all_rows if str(row.get("duration", "")).lower() == "long"],
        args.ids,
        args.limit,
    )

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["video_id"], []).append(row)

    memory_hashes = {
        video_id: file_sha256(args.memory_dir / "memory" / video_id / "memory.json")
        for video_id in sorted(groups)
    }
    results_path = prepare_results(args)
    config = evaluation_config(vars(args))
    provenance = {
        "qa_sha256": file_sha256(args.qa),
        "memory_sha256": memory_hashes,
        "prompt_sha256": system_prompt_sha256(),
        "protocol": (
            "complete-video; original-video frame decoding; "
            f"main visual age policy {'/'.join(map(str, FRAME_MAX_SIDES))}; no supplementary captions"
        ),
    }

    records_by_id = resume_records(results_path, rows, config, provenance) if args.resume else {}

    def save_results(*, final: bool = False) -> None:
        payload = save_evaluation(results_path, rows, records_by_id, config, provenance)
        if final:
            print(
                json.dumps({"accuracy": payload["accuracy"], "summary": payload["summary"]}),
                flush=True,
            )

    pending = {}
    for video_id, questions in groups.items():
        remaining = [row for row in questions if str(row["ID"]) not in records_by_id]
        if remaining:
            pending[video_id] = remaining
    if not pending:
        save_results(final=True)
        return

    faiss.omp_set_num_threads(1)
    embedder = create_embedder(args)
    indexes = {}
    for i, video_id in enumerate(pending, 1):
        print(f"Indexing {video_id} ({i}/{len(pending)})", flush=True)
        indexes[video_id] = prepare_video_indexes(video_id, args, embedder)

    print("Indexes ready. Starting Video-MME evaluation.", flush=True)
    token_counter = TokenCounter() if args.save_traces else None
    embedding_lock, frame_encode_text = locked_text_encoder(embedder)

    jobs: dict[Any, str] = {}

    def collect_one() -> None:
        future = next(as_completed(jobs))
        video_id = jobs.pop(future)
        record = compact_record(future.result())
        record["video_id"] = video_id
        records_by_id[record["id"]] = record
        save_results()
        print(
            video_id,
            record["id"],
            record["status"],
            record.get("passed"),
            record.get("error", ""),
            flush=True,
        )

    evaluate_video = video_presentation()(evaluate)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for video_id, questions in pending.items():
            text_path, frame_dir = indexes[video_id]
            memory = read_json(args.memory_dir / "memory" / video_id / "memory.json")
            payload = load_text_index(
                text_path, memory, memory_hashes[video_id], args.embedding_model
            )
            resources = prepare_vector_resources(memory, payload)
            frame_index = FrameIndex.load(
                frame_dir, embedding_model=args.embedding_model, time_axis="video_relative"
            )
            recent_builder = EvidenceNoteRecentBuilder(memory)
            frame_materializer = EvidenceMaterializer(args.data_dir)
            for row in questions:
                future = pool.submit(
                    evaluate_video,
                    row,
                    args=args,
                    frame_materializer=frame_materializer,
                    memory=resources.memory,
                    resources=resources,
                    embedder=embedder,
                    embedding_lock=embedding_lock,
                    frame_index=frame_index,
                    frame_encode_text=frame_encode_text,
                    token_counter=token_counter,
                    recent_builder=recent_builder,
                )
                jobs[future] = video_id
            while len(jobs) >= args.workers * 2:
                collect_one()

        while jobs:
            collect_one()

    save_results(final=True)


if __name__ == "__main__":
    main(parse_args())
