"""Shared utilities: defaults, JSON artifacts, IDs, identity, quality, time axis, and SRT parsing."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timedelta
from functools import lru_cache
from numbers import Real
from pathlib import Path
from typing import Any
from urllib.parse import unquote

# Service defaults

DEFAULT_MODEL = "qwen3.8-27b"
DEFAULT_API_BASE_URL = "http://127.0.0.1:8000/v1"


def download_dataset(dataset: str, folder: str, *, ignore: str | None = None) -> Path:
    """Download or resume a Hugging Face dataset snapshot into ``data/<folder>``."""
    from huggingface_hub import snapshot_download

    target = Path.cwd() / "data" / folder
    snapshot_download(dataset, repo_type="dataset", local_dir=target, ignore_patterns=ignore)
    return target


# Deterministic JSON artifacts, hashing, checkpoints, and build progress log


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any, *, compact: bool = False) -> None:
    """Atomically publish JSON so interrupted writers cannot leave empty files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            if compact:
                json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
            else:
                json.dump(value, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class StageCache:
    """File-backed checkpoint cache for resumable memory-construction stages."""

    def __init__(self, stage_dir: Path, force: bool = False) -> None:
        self.stage_dir = stage_dir
        self.force = force

    def load_checkpoint(self, name: str) -> Any | None:
        path = self.stage_dir / f"{name}.json"
        if self.force or not path.exists():
            return None
        record = read_json(path)
        if not isinstance(record, dict) or record.get("status") != "complete":
            return None
        return record.get("data")

    def save_checkpoint(self, name: str, data: Any) -> None:
        write_json(
            self.stage_dir / f"{name}.json",
            {
                "status": "complete",
                "data": data,
            },
        )
        (self.stage_dir / f"{name}.error.json").unlink(missing_ok=True)

    def save_checkpoint_failure(self, name: str, error: Exception) -> None:
        write_json(
            self.stage_dir / f"{name}.error.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )


def log_build(
    stage: str,
    *,
    status: str,
    day: str = "-",
    range_label: str = "-",
    chunk: str = "-",
    elapsed: float = 0.0,
    **details: Any,
) -> None:
    """Emit concise progress rows for memory construction."""
    scope = f"{day} range={range_label}"
    headline = f"[memory] {scope} | {stage}"
    if status in {"retry", "failed", "stopped"}:
        extra = [f"chunk={chunk}"] if chunk != "-" else []
        extra.extend(
            f"{key}={str(details[key]).replace(chr(10), ' ')}"
            for key in ("task", "attempt", "backoff", "error")
            if details.get(key) is not None
        )
        suffix = f" | {' | '.join(extra)}" if extra else ""
        print(f"{headline} {status}{suffix}", flush=True)
        return

    if stage == "scheduler":
        if status == "ready":
            print(
                f"[memory] queued={details.get('pending_events', 0)} ranges"
                f" | summaries={details.get('pending_summaries', 0)}"
                f" | workers={details.get('workers', 1)}",
                flush=True,
            )
        return

    if stage == "sampling" or status not in {"complete", "checkpoint", "cache_hit"}:
        return
    metrics = [f"chunk={chunk}"] if chunk != "-" else []
    metrics.append("cached" if status in {"checkpoint", "cache_hit"} else "done")
    metrics.extend(
        f"{key}={details[key]}"
        for key in ("fine", "events", "chunks")
        if details.get(key) is not None
    )
    metrics.append(f"time={elapsed:.1f}s")
    print(f"{headline} | {' | '.join(metrics)}", flush=True)


# Stable IDs and source-relative evidence locators


def stable_id(prefix: str, *parts: object, length: int = 16) -> str:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return f"{prefix}_{hashlib.sha256(payload).hexdigest()[:length]}"


def retrieval_note_id(event_id: str, index: int, text: str, source_ids: object) -> str:
    signature = json.dumps(
        [event_id, index, text.strip(), source_ids],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return "F_" + hashlib.sha256(signature.encode()).hexdigest()[:24]


def normalize_entity(value: str) -> str:
    return re.sub(r"[^0-9a-z\u3400-\u9fff]+", "", value.casefold())


def video_locator(relative_video_path: str, offset_seconds: float) -> str:
    return f"video://{relative_video_path}#t={offset_seconds:.3f}"


def frame_locator(relative_video_path: str, offset_seconds: float) -> str:
    return f"frame://{relative_video_path}#t={offset_seconds:.3f}"


_FRAME_URI = re.compile(r"^frame://(?P<source>[^#]+)#t=(?P<seconds>(?:0|[1-9]\d*)(?:\.\d+)?)$")
_VIDEO_URI = re.compile(r"^(?:video|video-range)://(?P<source>[^#]+)#(?P<fragment>[^#]+)$")


def _safe_source_path(value: str) -> str:
    """Return a decoded source-relative POSIX path or raise ``ValueError``."""
    source = unquote(value)
    if not source or "\x00" in source or source.startswith(("/", "\\")):
        raise ValueError("raw pointer source must be a non-empty relative path")
    if re.match(r"^[A-Za-z]:[\\/]", source):
        raise ValueError("raw pointer source must not contain a drive prefix")
    parts = re.split(r"[/\\]+", source)
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError("raw pointer source must not contain empty, dot, or parent segments")
    return "/".join(parts)


def parse_frame_locator(value: str) -> tuple[str, float]:
    """Parse ``frame://relative/video.mp4#t=seconds`` safely."""
    if not isinstance(value, str):
        raise ValueError("frame raw pointer must be a string")
    match = _FRAME_URI.fullmatch(value)
    if match is None:
        raise ValueError(
            "frame raw pointer must match frame://<relative-video>#t=<nonnegative-seconds>"
        )
    source = _safe_source_path(match["source"])
    seconds = float(match["seconds"])
    if not (seconds >= 0 and seconds < float("inf")):
        raise ValueError("frame timestamp must be finite and non-negative")
    return source, seconds


def parse_video_range_locator(value: str) -> tuple[str, str, str]:
    """Parse a direct Event video range pointer into ``(source, start, end)``."""
    if not isinstance(value, str):
        raise ValueError("video raw pointer must be a string")
    match = _VIDEO_URI.fullmatch(value)
    if match is None:
        raise ValueError(
            "Event raw pointer must match video:// or video-range://<relative-video>#..."
        )
    source = _safe_source_path(match["source"])
    pairs = match["fragment"].split("&")
    if any("=" not in part for part in pairs):
        raise ValueError("video range fragment must contain key=value pairs")
    params: dict[str, str] = {}
    for part in pairs:
        key, item = part.split("=", 1)
        if not key or key in params:
            raise ValueError("video range fragment contains duplicate or empty keys")
        params[key] = item
    if "start" not in params or "end" not in params:
        if set(params) == {"t"}:
            return source, params["t"], params["t"]
        raise ValueError("video range pointer must provide start and end")
    if set(params) != {"start", "end"}:
        raise ValueError("video range pointer supports only start and end")
    if not params["start"] or not params["end"]:
        raise ValueError("video range pointer start/end must be non-empty")
    return source, params["start"], params["end"]


# Identity normalization

SUBJECT_WEARERS = {
    "A1_JAKE": "Jake",
    "A2_ALICE": "Alice",
    "A3_TASHA": "Tasha",
    "A4_LUCIA": "Lucia",
    "A5_KATRINA": "Katrina",
    "A6_SHURE": "Shure",
}
ALL_SUBJECTS = tuple(SUBJECT_WEARERS)
DEFAULT_WEARER_IDENTITY = SUBJECT_WEARERS["A1_JAKE"]

_ENGLISH_WEARER = re.compile(
    r"(?<!\w)(?:(?:the)\s+)?(?:(?:camera)[\s-]+)?wearer"
    r"(?P<possessive>['’]s)?(?!\w)",
    re.IGNORECASE,
)
_CHINESE_WEARER_POSSESSIVE = re.compile(r"(?:相机)?佩戴者的")
_CHINESE_WEARER = re.compile(r"(?:相机)?佩戴者")

_SEMANTIC_TEXT_FIELDS = {
    "text",
    "primary_activity",
    "key",
    "description",
    "answerable_question",
}
_SEMANTIC_LIST_FIELDS = {"keywords", "people"}
_RAW_CONTAINER_FIELDS = {
    "captions",
    "transcripts",
    "evidence",
    "evidence_items",
    "raw_evidence",
    "annotations",
}


def normalize_wearer_text(
    value: str,
    *,
    identity: str | None = DEFAULT_WEARER_IDENTITY,
) -> str:
    """Replace safe wearer aliases in one semantic string (non-mutating, idempotent)."""
    if not isinstance(value, str) or identity is None:
        return value
    canonical = str(identity).strip() or DEFAULT_WEARER_IDENTITY

    def english_replace(match: re.Match[str]) -> str:
        return canonical + ("'s" if match.group("possessive") else "")

    result = _ENGLISH_WEARER.sub(english_replace, value)
    result = _CHINESE_WEARER_POSSESSIVE.sub(lambda _: canonical + "'s", result)
    return _CHINESE_WEARER.sub(lambda _: canonical, result)


def normalize_string_list(value: Any, *, identity: str | None) -> Any:
    if not isinstance(value, list):
        return value
    return [normalize_wearer_text(item, identity=identity) for item in value]


def normalize_semantic_tree(value: Any, *, identity: str | None) -> Any:
    """Normalize known semantic keys while skipping source-observation trees."""
    if isinstance(value, list):
        return [normalize_semantic_tree(item, identity=identity) for item in value]
    if not isinstance(value, Mapping):
        return value
    result: dict[str, Any] = {}
    for key, raw in value.items():
        if key in _RAW_CONTAINER_FIELDS:
            result[key] = deepcopy(raw)
        elif key in _SEMANTIC_TEXT_FIELDS:
            result[key] = normalize_wearer_text(raw, identity=identity)
        elif key in _SEMANTIC_LIST_FIELDS:
            result[key] = normalize_string_list(raw, identity=identity)
        elif key == "evidence_note" and isinstance(raw, list):
            normalized_notes: list[Any] = []
            for item in raw:
                if isinstance(item, Mapping):
                    copied = dict(item)
                    if isinstance(copied.get("text"), str):
                        copied["text"] = normalize_wearer_text(copied["text"], identity=identity)
                    normalized_notes.append(copied)
                else:
                    normalized_notes.append(deepcopy(item))
            result[key] = normalized_notes
        else:
            result[key] = normalize_semantic_tree(raw, identity=identity)
    return result


def normalize_event_record(
    event: Mapping[str, Any],
    *,
    identity: str | None = DEFAULT_WEARER_IDENTITY,
) -> dict[str, Any]:
    """Copy and normalize one Event or Event-like construction row."""
    result = normalize_semantic_tree(event, identity=identity)
    if "raw_ptr" in event:
        result["raw_ptr"] = deepcopy(event["raw_ptr"])
    return result


def artifact_identity(artifact: Mapping[str, Any]) -> str | None:
    value = artifact.get("wearer_identity")
    if "wearer_identity" in artifact and value is None:
        return None
    if isinstance(value, str) and value.strip():
        normalized = normalize_wearer_text(value)
        return normalized if normalized.strip() else DEFAULT_WEARER_IDENTITY
    return DEFAULT_WEARER_IDENTITY


_EXPLICIT_PERSON_NAME = re.compile(r"^[A-Z][A-Za-z'-]*(?:[ -][A-Z][A-Za-z'-]*){0,2}$")
_NON_PERSON_LABELS = {
    "a",
    "an",
    "the",
    "unknown",
    "someone",
    "person",
    "man",
    "woman",
    "speaker",
    "camera",
    "wearer",
    "camera wearer",
    "narrator",
    "other",
    "others",
    "guest",
    "male guest",
    "female guest",
    "neighbor",
    "friend",
    "dog boss",
    "puppy boss",
    "puppy owner",
    "group",
    "people",
    "crowd",
    "unknown person",
    "unidentified person",
    "boy",
    "girl",
    "kid",
    "child",
    "male",
    "female",
}


def explicit_person_name(value: str) -> str | None:
    """Keep model-provided proper names without inventing visual identities."""
    name = " ".join(value.split()) if isinstance(value, str) else ""
    if not _EXPLICIT_PERSON_NAME.fullmatch(name):
        return None
    return None if name.casefold() in _NON_PERSON_LABELS or "'s " in name.casefold() else name


def _normalize_events(data: Mapping[str, Any], identity: str | None) -> dict[str, Any]:
    result = deepcopy(dict(data))
    if isinstance(result.get("events"), list):
        result["events"] = [
            normalize_event_record(row, identity=identity) if isinstance(row, Mapping) else row
            for row in result["events"]
        ]
    return result


def normalize_memory_artifact(
    artifact: Mapping[str, Any],
    *,
    identity: str | None = None,
) -> dict[str, Any]:
    """Normalize Event/Evidence notes retrieval memory."""
    identity = identity or artifact_identity(artifact)
    result = _normalize_events(artifact, identity)
    if isinstance(result.get("wearer_identity"), str):
        result["wearer_identity"] = normalize_wearer_text(
            result["wearer_identity"], identity=identity
        )
    if isinstance(result.get("roster"), list):
        result["roster"] = normalize_string_list(result["roster"], identity=identity)
    if isinstance(result.get("evidence_note"), list):
        result["evidence_note"] = [
            normalize_semantic_tree(row, identity=identity) if isinstance(row, Mapping) else row
            for row in result["evidence_note"]
        ]
    return result


def normalize_event_stage_data(
    data: Mapping[str, Any],
    *,
    identity: str = DEFAULT_WEARER_IDENTITY,
) -> dict[str, Any]:
    """Copy an Event stage payload, preserving source observations."""
    result = _normalize_events(data, identity)
    if isinstance(result.get("open_event_frontier"), list):
        result["open_event_frontier"] = normalize_semantic_tree(
            result["open_event_frontier"], identity=identity
        )
    if isinstance(result.get("debug"), Mapping):
        result["debug"] = normalize_semantic_tree(result["debug"], identity=identity)
    return result


# Published memory quality safeguards

_PLACEHOLDER = re.compile(r"^(?:placeholder|dummy|todo|tbd|test event)[.!\s]*$", re.I)
_TIME_ONLY = re.compile(
    r"^(?:DAY\d+(?:\s+|T))?\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?"
    r"(?:\s*[–—-]\s*\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?"
    r"(?:[+-]\d{2}:\d{2})?$",
    re.I,
)


def is_time_only_event_text(text: str) -> bool:
    """A timestamp/range is navigation metadata, not an activity description."""
    return isinstance(text, str) and bool(_TIME_ONLY.fullmatch(text.strip()))


def is_placeholder_event_text(text: str) -> bool:
    """Recognize a wholly synthetic fine-event summary, never keyword matches."""
    if not isinstance(text, str):
        return False
    summary = text.strip()
    if summary.startswith("Event summary:"):
        summary = summary[len("Event summary:") :].strip()
        summary = summary.split("\nSpecific evidence_note:", 1)[0].strip()
    return bool(_PLACEHOLDER.fullmatch(summary))


def is_placeholder_fine_event(event: Mapping[str, Any]) -> bool:
    return isinstance(event, Mapping) and is_placeholder_event_text(event.get("text", ""))


# Time-axis parsing and arithmetic (ISO, day-relative, and video-relative)

_DAY_TIME = re.compile(
    r"^DAY(?P<day>[1-9]\d*)T(?P<hour>\d{2}):(?P<minute>\d{2}):"
    r"(?P<second>\d{2})(?:\.(?P<fraction>\d+))?(?P<timezone>Z|[+-]\d{2}:\d{2})?$",
    re.IGNORECASE,
)

TIME_AXES = frozenset({"real_world", "day_relative", "video_relative"})
MEMORY_TIME_AXES = frozenset({"day_relative", "video_relative"})
SECONDS_PER_DAY = 86_400


def _offset_seconds(timezone: str | None) -> int:
    if not timezone or timezone.upper() == "Z":
        return 0
    hours, minutes = map(int, timezone[1:].split(":"))
    if hours > 23 or minutes > 59:
        raise ValueError("invalid timezone offset")
    return (-1 if timezone[0] == "-" else 1) * (hours * 3600 + minutes * 60)


def parse_timestamp(
    value: str | int | float,
    *,
    allow_iso: bool = True,
    require_day_timezone: bool = False,
) -> datetime | float:
    """Parse DAYnT... timestamps, numeric relative seconds, or optional ISO datetimes."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a timestamp")
    if isinstance(value, Real):
        seconds = float(value)
        if not math.isfinite(seconds):
            raise ValueError("relative time must be finite")
        return seconds
    if not isinstance(value, str):
        raise ValueError("time must use DAYnT... or numeric relative seconds")
    match = _DAY_TIME.fullmatch(value)
    if match:
        if require_day_timezone and match["timezone"] is None:
            raise ValueError("day-relative time must include a timezone")
        hour, minute, second = (int(match[key]) for key in ("hour", "minute", "second"))
        if hour > 23 or minute > 59 or second > 59:
            raise ValueError("invalid DAY clock")
        fraction = int((match["fraction"] or "")[:6].ljust(6, "0")) / 1_000_000
        return (
            (int(match["day"]) - 1) * SECONDS_PER_DAY
            + hour * 3600
            + minute * 60
            + second
            + fraction
            - _offset_seconds(match["timezone"])
        )
    try:
        seconds = float(value)
    except ValueError as exc:
        if not allow_iso:
            raise ValueError("time must use DAYnT... or numeric relative seconds") from exc
    else:
        if not math.isfinite(seconds):
            raise ValueError("relative time must be finite")
        return seconds
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)


def parse_memory_timestamp(value: str | int | float) -> float:
    """Parse dataset-native DAYn timestamps or numeric relative seconds for memory construction."""
    return float(parse_timestamp(value, allow_iso=False, require_day_timezone=True))


def parse_axis_time(
    value: object,
    axis: str,
    *,
    allowed_axes: frozenset[str] = TIME_AXES,
) -> datetime | float:
    """Parse a timestamp strictly according to the declared time axis."""
    if axis not in allowed_axes:
        raise ValueError(f"unknown time axis {axis!r}")
    if axis == "video_relative":
        if isinstance(value, bool):
            raise ValueError("video-relative time must be numeric seconds")
        try:
            seconds = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("video-relative time must be numeric seconds") from exc
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("video-relative time must be finite and non-negative")
        return seconds
    if axis == "day_relative":
        if isinstance(value, bool):
            raise ValueError("boolean is not a timestamp")
        if isinstance(value, Real):
            seconds = float(value)
            if math.isfinite(seconds):
                return seconds
            raise ValueError("day-relative time must be finite seconds")
        if not isinstance(value, str) or _DAY_TIME.fullmatch(value) is None:
            raise ValueError("day-relative time must match DAYnT...")
        return parse_timestamp(value, allow_iso=False, require_day_timezone=True)
    parsed = value if isinstance(value, datetime) else parse_timestamp(value, allow_iso=True)
    if not isinstance(parsed, datetime) or parsed.tzinfo is None:
        raise ValueError("real-world timestamps must include a timezone")
    return parsed


def parse_memory_axis_time(value: object, axis: str) -> float:
    """Parse dataset-native relative times without a fabricated calendar date."""
    return float(parse_axis_time(value, axis, allowed_axes=MEMORY_TIME_AXES))


def add_seconds(value: datetime | float, seconds: float) -> datetime | float:
    return value + timedelta(seconds=seconds) if isinstance(value, datetime) else value + seconds


def seconds_between(end: datetime | float, start: datetime | float) -> float:
    delta = end - start
    return delta.total_seconds() if isinstance(delta, timedelta) else float(delta)


def format_day_timestamp(seconds: float, timezone: str) -> str:
    """Format elapsed DAY seconds back to the dataset-native timestamp."""
    micros = round((seconds + _offset_seconds(timezone)) * 1_000_000)
    day, micros = divmod(micros, SECONDS_PER_DAY * 1_000_000)
    hour, micros = divmod(micros, 3_600_000_000)
    minute, micros = divmod(micros, 60_000_000)
    second, microsecond = divmod(micros, 1_000_000)
    clock = f"{hour:02}:{minute:02}:{second:02}"
    if microsecond:
        clock += f".{microsecond:06d}".rstrip("0")
    return f"DAY{day + 1}T{clock}{timezone}"


def _day_number(value: object) -> int:
    match = re.fullmatch(r"DAY(?P<day>[1-9]\d*)", str(value), re.IGNORECASE)
    if match is None:
        raise ValueError(f"invalid day label: {value!r}")
    return int(match["day"])


def _clock(raw: object) -> tuple[int, int, int, int]:
    value = str(raw).strip().zfill(8)
    if not re.fullmatch(r"\d{8}", value):
        raise ValueError(f"invalid EgoLife time: {raw!r}")
    hour, minute, second, centisecond = (
        int(value[:2]),
        int(value[2:4]),
        int(value[4:6]),
        int(value[6:]),
    )
    if hour > 23 or minute > 59 or second > 59 or centisecond > 99:
        raise ValueError(f"invalid EgoLife clock: {raw!r}")
    return hour, minute, second, centisecond


def egolife_timestamp(day: object, raw: object, timezone_text: str) -> str:
    number = _day_number(day)
    hour, minute, second, centisecond = _clock(raw)
    return f"DAY{number}T{hour:02d}:{minute:02d}:{second:02d}.{centisecond:02d}{timezone_text}"


def day_clock(seconds: float, timezone: str) -> str:
    return format_day_timestamp(seconds, timezone).split("T", 1)[1].removesuffix(timezone)


def format_axis_time(value: float, axis: str, timezone: str) -> str | float:
    if axis == "day_relative":
        return format_day_timestamp(float(value), timezone)
    if axis == "video_relative":
        return round(float(value), 6)
    raise ValueError(f"unknown time axis {axis!r}")


def format_like(value: datetime | float, template: str) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    match = _DAY_TIME.fullmatch(template)
    if match:
        return format_day_timestamp(float(value), match["timezone"] or "+00:00")
    return str(round(float(value), 6))


def shift_timestamp(value: str, seconds: float) -> str:
    return format_like(
        add_seconds(parse_timestamp(value, allow_iso=False, require_day_timezone=True), seconds),
        value,
    )


def compare_axis_time(
    left: object,
    right: object,
    axis: str,
    *,
    allowed_axes: frozenset[str] = TIME_AXES,
) -> int:
    left_value = parse_axis_time(left, axis, allowed_axes=allowed_axes)
    right_value = parse_axis_time(right, axis, allowed_axes=allowed_axes)
    return (left_value > right_value) - (left_value < right_value)


def compare_memory_axis_time(left: object, right: object, axis: str) -> int:
    return compare_axis_time(left, right, axis, allowed_axes=MEMORY_TIME_AXES)


# SRT subtitle parser (shared across EgoLife preparation and Video-MME)

_SRT_TIMING = re.compile(
    r"^(\d{2,}):(\d{2}):(\d{2})[,.]+(\d{1,3})\s*-->\s*"
    r"(\d{2,}):(\d{2}):(\d{2})[,.]+(\d{1,3})(?:\s+.*)?$"
)
_SRT_STYLE = re.compile(r"</?(?:font|b|i|u|s)(?:\s[^>]*)?>", re.IGNORECASE)


def _srt_seconds(parts: tuple[str, ...]) -> float:
    hour, minute, second, fraction = parts
    if int(minute) >= 60 or int(second) >= 60:
        raise ValueError(f"Invalid subtitle clock: {parts}")
    return int(hour) * 3600 + int(minute) * 60 + int(second) + int(fraction) / 10 ** len(fraction)


@lru_cache(maxsize=32)
def _subtitle_rows(
    path: Path, size: int, mtime_ns: int, ctime_ns: int
) -> tuple[dict[str, Any], ...]:
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    timing_rows = []
    for position, line in enumerate(lines):
        match = _SRT_TIMING.fullmatch(line.strip())
        if match:
            timing_rows.append((position, match))
        elif re.match(r"\s*\d+:\d+:.*-->", line):
            raise ValueError(f"Malformed SRT timestamp at line {position + 1}: {path}")
    if text.strip() and not timing_rows:
        raise ValueError(f"No SRT timestamps found: {path}")
    rows = []
    for index, (position, match) in enumerate(timing_rows):
        start, end = _srt_seconds(match.groups()[:4]), _srt_seconds(match.groups()[4:])
        original_end = end
        if end < start:
            raise ValueError(f"Reversed SRT cue {index + 1}: {path}")
        if end == start:
            end += 0.000001
        stop = timing_rows[index + 1][0] if index + 1 < len(timing_rows) else len(lines)
        if index + 1 < len(timing_rows) and lines[stop - 1].strip().isdigit():
            stop -= 1
        raw = "\n".join(lines[position + 1 : stop]).strip()
        body = html.unescape(_SRT_STYLE.sub("", raw)).strip()
        if body:
            rows.append(
                {
                    "index": index,
                    "start": start,
                    "end": end,
                    "original_end": original_end,
                    "text": body,
                    "raw_text": raw,
                }
            )
    return tuple(rows)


def subtitle_rows(path: Path) -> tuple[dict[str, Any], ...]:
    stat = path.stat()
    return _subtitle_rows(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
