#!/usr/bin/env python3
"""Build one memory per video in the Video-MME Long split."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from evamm.common.prompts import VIDEOMME_MEMORY_PROMPT
from evamm.common.utils import content_hash, read_json, subtitle_rows, write_json
from evamm.datasets.videomme import video_duration
from evamm.memory.config import (
    BuildConfig,
    CollectionConfig,
    RangeSpec,
    add_common_build_arguments,
    load_build_config,
)
from evamm.memory.evidence import attach_evidence_note_memory, build_event_evidence_index
from evamm.memory.schema import MEMORY_SCHEMA_VERSION, validate_memory
from evamm.memory.sequence import (
    EVENT_BUILDER_VERSION,
    EVENT_PUBLICATION_VERSION,
    build_collection,
    chunk_ranges,
    event_chunk_config,
    fine_event_prompt_hash,
)


def video_ids(annotation: Path) -> list[str]:
    """Extract validated IDs for the Long split without using question or answer fields."""
    if annotation.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Parquet input requires pyarrow; alternatively pass --annotation with Video-MME JSON."
            ) from exc
        table = pq.read_table(annotation, columns=["videoID", "duration"])
        rows = table.rename_columns(["video_id", "duration"]).to_pylist()
    else:
        rows = read_json(annotation)
    ids = set()
    for row in rows:
        if str(row.get("duration", "")).lower() != "long":
            continue
        value = row["video_id"]
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"Invalid long video ID: {value!r}")
        ids.add(value)
    if not ids:
        raise ValueError("No long Video-MME videos found")
    return sorted(ids)


def _source_config(config: CollectionConfig) -> BuildConfig:
    start, end = config.range_interval(config.ranges[0])
    result = event_chunk_config(config, start, end, prior_frontier=(), final_window=True)
    result.validate()
    return result


def prepare_video(
    args: argparse.Namespace,
    master: dict[str, Any],
    video_id: str,
) -> tuple[CollectionConfig, dict[str, Any]]:
    video = args.data_dir / "videos/data" / f"{video_id}.mp4"
    if not video.is_file():
        raise FileNotFoundError(video)
    subtitles = None if args.without_subtitles else args.subtitle_dir / f"{video_id}.srt"
    if subtitles is not None and not subtitles.is_file():
        raise FileNotFoundError(
            f"Missing subtitles: {subtitles}. Supply --subtitle-dir or explicitly use --without-subtitles."
        )
    cues = subtitle_rows(subtitles) if subtitles is not None else ()
    duration = video_duration(video)
    values = dict(master["collection"])
    values.update(
        {
            "data_dir": args.data_dir,
            "output_dir": args.output_dir / video_id,
            "work_dir": args.work_dir / "build" / video_id,
            "ranges": (RangeSpec("0", str(duration)),),
            "subject_id": video_id,
            "scope_id": f"VIDEOMME_{video_id}",
            "wearer_identity": None,
            "roster": (),
            "source_video": video,
            "source_subtitles": subtitles,
            "event_instructions": VIDEOMME_MEMORY_PROMPT,
            "force": args.force or bool(values.get("force", False)),
        }
    )
    config = CollectionConfig(**values)
    config.validate()
    settings = json.loads(json.dumps(asdict(config), default=str))
    settings.pop("force")
    # Windows within a video share the open Event frontier and run sequentially.
    settings["max_concurrency"] = 1
    source = _source_config(config).media_source_fingerprint()
    identity = {
        "event_builder_version": EVENT_BUILDER_VERSION,
        "event_prompt_hash": fine_event_prompt_hash(instructions=VIDEOMME_MEMORY_PROMPT),
        "settings": settings,
        "source": source,
    }
    plan = {
        "video_id": video_id,
        "duration_seconds": duration,
        "subtitle_cues": len(cues),
        "protocol": "video_only" if subtitles is None else "video_with_subtitles",
        "windows": len(chunk_ranges(config)),
        "input_fingerprint": content_hash(identity),
        **identity,
    }
    return config, plan


@contextmanager
def _video_lock(work_dir: Path):
    work_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another build owns {work_dir}") from exc
        yield
    finally:
        os.close(fd)


def build_video(config: CollectionConfig, plan: dict[str, Any]) -> Path:
    """Build or reuse the compact memory for one video."""
    with ExitStack() as locks:
        for directory in sorted({config.work_dir.resolve(), config.output_dir.resolve()}):
            locks.enter_context(_video_lock(directory))
        memory_path = config.output_dir / "memory.json"
        manifest_path = config.work_dir / "memory_build_manifest.json"
        if manifest_path.exists() and not config.force:
            manifest = read_json(manifest_path)
            if manifest.get("input_fingerprint") != plan["input_fingerprint"]:
                raise ValueError(
                    f"Inputs or settings changed for {plan['video_id']}. "
                    "Use --force to rebuild or choose new output and work directories."
                )
            if (
                manifest.get("complete")
                and manifest.get("event_publication_version") == EVENT_PUBLICATION_VERSION
                and memory_path.is_file()
            ):
                memory = read_json(memory_path)
                if content_hash(memory) == manifest["memory_hash"]:
                    validate_memory(memory)
                    return memory_path
        write_json(
            manifest_path, {"complete": False, "input_fingerprint": plan["input_fingerprint"]}
        )
        result = build_collection(replace(config, output_dir=config.work_dir / "artifacts"))
        if result.stopped_early:
            raise RuntimeError(f"Incomplete video {config.scope_id}: {result.stop_reason}")
        event_memory = read_json(result.event_memory_path)
        build_manifest = read_json(result.manifest_path)
        stages = [Path(row["stage"]) for row in build_manifest["processing_chunks"]]
        index = build_event_evidence_index(event_memory, stages)
        memory = {key: value for key, value in event_memory.items() if key != "memory_type"}
        memory["schema_version"] = MEMORY_SCHEMA_VERSION
        memory = attach_evidence_note_memory(memory, index)
        write_json(memory_path, memory)
        write_json(
            manifest_path,
            {
                "complete": True,
                "event_publication_version": EVENT_PUBLICATION_VERSION,
                "input_fingerprint": plan["input_fingerprint"],
                "memory_hash": content_hash(memory),
            },
        )
        return memory_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_build_arguments(parser, "configs/videomme.json")
    parser.add_argument("--annotation", "--questions", type=Path)
    parser.add_argument("--subtitle-dir", type=Path)
    parser.add_argument("--without-subtitles", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, help="Write <video_id>/memory.json under this directory."
    )
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument(
        "--video-id",
        action="append",
        help="One long video; repeat to select several. Default: all long videos.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Read actual media/subtitles and save the build plan; no model calls.",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    workdir = Path.cwd()
    master, workers = load_build_config(
        args,
        env_dataset_var="EVAMM_VIDEOMME_DIR",
        default_dataset_dir="data/Video-MME-prepared",
    )
    if int(master["collection"].get("request_timeout_seconds", 900)) <= 0:
        raise SystemExit("Timeout must be positive")
    args.data_dir = Path(master["data_dir"]).absolute()
    args.output_dir = (
        Path(args.output_dir or master.get("output_dir") or workdir / "outputs/videomme/memory")
        .expanduser()
        .absolute()
    )
    args.work_dir = (
        Path(args.work_dir or master.get("work_dir") or workdir / "outputs/videomme/checkpoints")
        .expanduser()
        .absolute()
    )
    args.subtitle_dir = (args.subtitle_dir or args.data_dir / "subtitles/subtitle").absolute()
    default_json = args.data_dir / "videomme/test.json"
    args.annotation = args.annotation or (
        default_json
        if default_json.is_file()
        else args.data_dir / "videomme/test-00000-of-00001.parquet"
    )
    ids = video_ids(args.annotation)
    if args.video_id:
        unknown = set(args.video_id) - set(ids)
        if unknown:
            raise SystemExit(f"Not in the long split: {sorted(unknown)}")
        ids = sorted(set(args.video_id))
    prepared = [prepare_video(args, master, video_id) for video_id in ids]
    write_json(
        args.work_dir / "build_plan.json",
        {
            "annotation": str(args.annotation),
            "concurrency": workers,
            "videos": [plan for _, plan in prepared],
        },
    )
    print(
        f"Prepared {len(prepared)} long videos; data_dir={args.data_dir}; subtitles={not args.without_subtitles}",
        flush=True,
    )
    if args.prepare_only:
        return
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(build_video, config, plan): plan["video_id"] for config, plan in prepared
        }
        for finished, future in enumerate(as_completed(jobs), 1):
            video_id = jobs[future]
            try:
                path = future.result()
                print(json.dumps({"video_id": video_id, "memory": str(path)}), flush=True)
            except Exception as exc:
                failures.append({"video_id": video_id, "error": f"{type(exc).__name__}: {exc}"})
                print(f"FAILED {video_id}: {exc}", flush=True)
            write_json(
                args.work_dir / "status.json",
                {
                    "finished": finished,
                    "total": len(prepared),
                    "failures": failures,
                },
            )
    if failures:
        raise RuntimeError(f"Memory construction failed: {failures}")


if __name__ == "__main__":
    main(parse_args())
