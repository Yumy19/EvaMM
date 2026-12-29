#!/usr/bin/env python3
"""Prepare Video-MME Long questions, videos and subtitles."""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from evamm.common.utils import download_dataset


def _extract(archive: Path, directory: Path) -> None:
    extract_dir = directory.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            target = extract_dir / member.filename
            if not target.resolve().is_relative_to(extract_dir) or target.is_symlink():
                raise ValueError(f"Invalid archive path: {member.filename}")
            if target.is_file() and target.stat().st_size == member.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                pending = Path(temp) / "part"
                with bundle.open(member) as source, pending.open("wb") as output:
                    shutil.copyfileobj(source, output)
                pending.replace(target)


def question_row(row: dict[str, Any]) -> dict[str, Any]:
    choices = {
        f"choice_{letter}": re.sub(r"^[A-D][.)]\s*", "", text).strip()
        for letter, text in zip("abcd", row["options"], strict=True)
    }
    return {
        "ID": row["question_id"],
        "type": row["task_type"],
        "video_id": row["videoID"],
        "duration": row["duration"],
        "domain": row["domain"],
        "sub_category": row["sub_category"],
        "url": row["url"],
        "question": row["question"],
        **choices,
        "answer": row["answer"],
    }


def _srt_timestamp(seconds: float) -> str:
    minutes, ms = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{ms // 1000:02},{ms % 1000:03}"


def transcribe(model: Any, video: Path) -> str:
    segments, _ = model.transcribe(str(video), vad_filter=True, condition_on_previous_text=True)
    cues = []
    for segment in segments:
        text = " ".join(segment.text.split())
        if text:
            times = f"{_srt_timestamp(segment.start)} --> {_srt_timestamp(segment.end)}"
            cues.append(f"{len(cues) + 1}\n{times}\n{text}\n\n")
    return "".join(cues)


def prepare_video_file(source: Path, target: Path, *, copy_video: bool) -> None:
    """Keep frame pointers inside the prepared dataset directory."""
    if target.is_symlink():
        raise ValueError(f"Refusing linked video: {target}")
    if target.exists():
        if not target.samefile(source) and not (
            copy_video and filecmp.cmp(source, target, shallow=False)
        ):
            raise ValueError(f"Conflicting video at {target}. Choose a fresh --output-dir.")
        return
    if copy_video:
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    else:
        try:
            target.hardlink_to(source.resolve(strict=True))
        except OSError as exc:
            raise OSError(f"Cannot hard-link {source}. Use --copy-videos if needed: {exc}") from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        help="Existing extracted dataset. Defaults to downloading into data/Video-MME.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            os.getenv("EVAMM_VIDEOMME_DIR") or Path.cwd() / "data/Video-MME-prepared"
        ).expanduser(),
    )
    parser.add_argument(
        "--supplement-dir", type=Path, help="Directory of additional <video_id>.srt tracks"
    )
    parser.add_argument(
        "--asr-model",
        default="distil-large-v3.5",
        help="Run faster-whisper on remaining gaps using this model or path",
    )
    parser.add_argument(
        "--copy-videos", action="store_true", help="Copy Long videos instead of hard-linking them"
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    raw = args.raw_dir
    if raw is None:
        raw = download_dataset("lmms-eval/Video-MME", "Video-MME")
        for archive in sorted(raw.glob("videos_chunked_*.zip")):
            _extract(archive, raw / "videos")
        if (raw / "subtitle.zip").is_file():
            _extract(raw / "subtitle.zip", raw / "subtitles")

    raw, out = raw.resolve(), args.output_dir.resolve()
    if raw == out:
        raise SystemExit("Choose a separate output directory for prepared data")
    rows = pq.read_table(raw / "videomme/test-00000-of-00001.parquet").to_pylist()
    questions = [
        question_row(row) for row in rows if str(row.get("duration", "")).lower() == "long"
    ]
    ids = sorted({q["video_id"] for q in questions})
    if (
        len(ids) != 300
        or len({q["ID"] for q in questions}) != len(questions)
        or len(questions) != 900
    ):
        raise SystemExit("Expected 300 long videos and 900 distinct questions")
    tracks = out / "subtitles/subtitle"
    qa = out / "videomme/test.json"
    videos = out / "videos/data"
    if videos.is_symlink():
        raise SystemExit(
            f"{videos} is a symlink. Choose a fresh --output-dir or remove only this symlink and rerun."
        )
    folders = [qa.parent, out / "videos", videos, tracks]
    for folder in folders:
        if folder.is_symlink() or not folder.resolve().is_relative_to(out):
            raise SystemExit(f"Refusing to write through a linked output directory: {folder}")
        folder.mkdir(parents=True, exist_ok=True)
    if qa.exists():
        existing = json.loads(qa.read_text(encoding="utf-8"))
        for row in existing:
            row.pop("query_time", None)
            row.pop("target_time", None)
        if existing != questions:
            raise SystemExit(f"Existing annotations differ: {qa}")
    missing = []
    for video_id in ids:
        video = raw / "videos/data" / f"{video_id}.mp4"
        if not re.fullmatch(r"[\w-]+", video_id) or not video.is_file():
            raise SystemExit(f"Missing or invalid video: {video_id}")
        prepare_video_file(video, videos / video.name, copy_video=args.copy_videos)
        target = tracks / f"{video_id}.srt"
        source = raw / "subtitles/subtitle" / target.name
        if not source.is_file() and args.supplement_dir:
            source = args.supplement_dir / target.name
        if target.is_file():
            if source.is_file() and not target.samefile(source):
                raise ValueError(f"Conflicting subtitle at {target}. Choose a fresh --output-dir.")
        elif target.is_symlink():
            raise ValueError(f"Broken subtitle link at {target}. Choose a fresh --output-dir.")
        elif source.is_file():
            target.symlink_to(source.resolve(strict=True))
        else:
            missing.append(video_id)
    if missing:
        from faster_whisper import WhisperModel

        model = WhisperModel(args.asr_model)
        for video_id in missing:
            text = transcribe(model, out / "videos/data" / f"{video_id}.mp4")
            target = tracks / f"{video_id}.srt"
            with target.open("x", encoding="utf-8") as stream:
                stream.write(text)
    if not qa.exists():
        with qa.open("x", encoding="utf-8") as stream:
            json.dump(questions, stream, ensure_ascii=False, indent=2)
    print(f"Prepared {len(ids)} videos and {len(questions)} questions.")
    empty = [video_id for video_id in ids if not (tracks / f"{video_id}.srt").stat().st_size]
    if empty:
        print(f"Empty tracks: {empty}")


if __name__ == "__main__":
    main(parse_args())
