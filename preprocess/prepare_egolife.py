#!/usr/bin/env python3
"""Prepare EgoLife videos and synchronize captions and dialogue for EgoLifeQA and Ego-R1.

The hourly Sync format and alignment follow WorldMM (Apache-2.0).
https://github.com/wgcyeo/WorldMM/tree/main/data/EgoLife/utils
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from evamm.common.llm import post_json
from evamm.common.prompts import TRANSLATION_PROMPT
from evamm.common.utils import DEFAULT_API_BASE_URL, DEFAULT_MODEL, download_dataset, subtitle_rows


def hour_start(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1][:2]) * 3600


def clock_hhmmss(seconds: int) -> str:
    hours, remaining = divmod(seconds, 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{hours:02d}{minutes:02d}{seconds:02d}"


def video_time(path: Path) -> float:
    stamp = path.stem.rsplit("_", 1)[1].zfill(8)
    return int(stamp[:2]) * 3600 + int(stamp[2:4]) * 60 + int(stamp[4:]) / 100


def translate(text: str, model: str, base_url: str) -> str:
    response = post_json(
        "/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": TRANSLATION_PROMPT},
                {"role": "user", "content": text},
            ],
        },
        timeout=120,
        base_url=base_url,
    )
    return response["choices"][0]["message"]["content"].strip()


def captions(
    path: Path, translated: Path, pool: ThreadPoolExecutor, model: str, base_url: str
) -> list[dict[str, Any]]:
    records: dict[tuple[str, str], str] = {}
    if translated.is_file():
        with translated.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if "request_hash" in record:
                        records[record["custom_id"], record["request_hash"]] = record[
                            "translated_text"
                        ]

    rows = []
    pending = []
    hour = hour_start(path)
    subject, day = path.parent.parent.name, path.parent.name
    for cue in subtitle_rows(path):
        start = clock_hhmmss(hour + int(cue["start"]))
        end = clock_hhmmss(hour + int(cue["original_end"]))
        key = f"{cue['index'] + 1}-{subject}-{day}-{start}-{end}"
        text = cue["raw_text"]
        request = json.dumps([model, base_url, TRANSLATION_PROMPT, text]).encode()
        cache_key = (key, hashlib.sha256(request).hexdigest())
        rows.append((cache_key, int(start), int(end)))
        if cache_key not in records:
            pending.append((cache_key, text))

    if pending:
        translated.parent.mkdir(parents=True, exist_ok=True)
        futures = {pool.submit(translate, text, model, base_url): key for key, text in pending}
        with translated.open("a", encoding="utf-8") as stream:
            try:
                for future in as_completed(futures):
                    key = futures[future]
                    translation = future.result()
                    records[key] = translation
                    record = {
                        "custom_id": key[0],
                        "request_hash": key[1],
                        "translated_text": translation,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
            finally:
                for future in futures:
                    future.cancel()

    return [
        {"start": start, "end": end, "text": records[key], "type": "caption"}
        for key, start, end in rows
    ]


def transcripts(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    hour = hour_start(path)
    return [
        {
            "start": int(clock_hhmmss(hour + int(cue["start"]))),
            "end": int(clock_hhmmss(hour + int(cue["original_end"]))),
            "text": cue["raw_text"].splitlines()[-1].strip(),
            "type": "transcript",
        }
        for cue in subtitle_rows(path)
    ]


def synchronize(hour: int, videos: list[Path], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slots: dict[int, str] = {}
    for video in videos:
        timestamp = video_time(video)
        if hour <= timestamp < hour + 3600:
            slot = hour + int((timestamp - hour) // 30) * 30
            slots.setdefault(slot, video.name)

    rows.sort(key=lambda row: row["start"])
    result = []
    for slot, video in sorted(slots.items()):
        start, end = int(clock_hhmmss(slot)), int(clock_hhmmss(slot + 30))
        data = [row for row in rows if start <= row["start"] and row["end"] <= end]
        if data:
            result.append({"video_file": video, "data": data})
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Existing EgoLife directory. Defaults to EVAMM_EGOLIFE_DIR or data/EgoLife.",
    )
    parser.add_argument("--model", default=os.getenv("EVAMM_MODEL") or DEFAULT_MODEL)
    parser.add_argument(
        "--api-base-url", default=os.getenv("OPENAI_BASE_URL") or DEFAULT_API_BASE_URL
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Use prebuilt memories and skip caption translation and synchronization",
    )
    parser.add_argument(
        "--refresh-sync",
        action="store_true",
        help="Regenerate existing Sync files using current captions, transcripts and model",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> None:
    if args.data_dir is None and not os.getenv("EVAMM_EGOLIFE_DIR"):
        data_dir = download_dataset(
            "lmms-lab/EgoLife", "EgoLife", ignore="EgoLifeCap/*" if args.eval_only else None
        )
    else:
        data_dir = Path(args.data_dir or os.environ["EVAMM_EGOLIFE_DIR"]).expanduser()
    if not os.getenv("EVAMM_EGOR1_DIR"):
        download_dataset("Ego-R1/Ego-R1-Bench", "Ego-R1-Bench")

    if args.eval_only:
        if not data_dir.is_dir():
            raise SystemExit(f"EgoLife dataset not found: {data_dir}")
        print(f"Using EgoLife videos from {data_dir}. Skipping caption preparation.")
        return
    cap = data_dir / "EgoLifeCap"
    dense = cap / "DenseCaption"
    sources = sorted(dense.glob("A*/DAY*/*.srt"))
    if not sources:
        raise SystemExit(f"No EgoLife dense captions found in {dense}")
    sync = cap / "Sync"
    sync.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for source in sources:
            target = sync / (source.stem + ".json")
            if target.is_file() and not args.refresh_sync:
                continue
            subject, day = source.parent.parent.name, source.parent.name
            hour = hour_start(source)
            videos = sorted(
                (data_dir / subject / day).glob(f"{day}_{subject}_{hour // 3600:02d}*.mp4")
            )
            if not videos:
                continue
            rows = captions(
                source,
                dense / "translated" / (source.stem + ".jsonl"),
                pool,
                args.model,
                args.api_base_url,
            )
            rows.extend(transcripts(cap / "Transcript" / source.relative_to(dense)))
            result = synchronize(hour, videos, rows)
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=sync, delete=False
            ) as stream:
                json.dump(result, stream, ensure_ascii=False, indent=4)
                temp = Path(stream.name)
            temp.replace(target)
            print(target, flush=True)


if __name__ == "__main__":
    main(parse_args())
