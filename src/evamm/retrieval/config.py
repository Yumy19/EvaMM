"""Retrieval parameters, optional trace token counting, and presentation context."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

AROUND_WINDOW_SECONDS = 15 * 60
BEAM_WIDTH = 64
BRANCH_SCORE_POLICY = "rank_gain"
BRANCH_RELATIVE_THRESHOLD = 0.0
PATH_TOP_K = 20
FRAMES_PER_EVENT = 1
MAX_SEARCH_NODES = 3
MAX_INPUT_IMAGES = 20
FRAME_MAX_SIDES = (768, 512, 256)
CURRENT_IMAGE_MAX_SIDE = FRAME_MAX_SIDES[0]

RETRIEVAL_OPTIONS = {
    "relative_threshold": 0.0,
    "event_relative_threshold": None,
    "evidence_note_relative_threshold": None,
    "event_min_similarity": 0.3,
    "evidence_note_min_similarity": 0.3,
    "event_top_k": BEAM_WIDTH,
}

CANDIDATE_OPTIONS = {
    "branch_rank_width": BEAM_WIDTH,
    "branch_score_policy": BRANCH_SCORE_POLICY,
    "branch_candidate_k": BEAM_WIDTH,
    "branch_candidate_relative": BRANCH_RELATIVE_THRESHOLD,
}

DEFAULT_EMBEDDING_MODEL = Path(
    os.getenv("EVAMM_EMBEDDING_MODEL", "Qwen/Qwen3-VL-Embedding-2B")
).expanduser()
INDEX_BATCH_SIZE = 64
RETRIEVAL_BATCH_SIZE = 8
EMBEDDING_DIM = 1024
EMBEDDING_IMAGE_MAX_SIDE = 768
EMBEDDING_INSTRUCTION = (
    "Retrieve memories relevant to the query, including what happened, what was said, "
    "and other specific details."
)

AGENT_DEFAULTS = {
    "temperature": 1.0,
    "reasoning_effort": "medium",
    "timeout": 1200,
}


# Trace-only evidence token counts

DEFAULT_TOKENIZER_MODEL = Path(
    os.getenv("EVAMM_TOKENIZER_MODEL", "Qwen/Qwen3.8-27B-FP8")
).expanduser()


class TokenCounter:
    """Count evidence tokens locally without loading model weights."""

    def __init__(self, model_path: str | Path = DEFAULT_TOKENIZER_MODEL) -> None:
        from transformers import AutoTokenizer

        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=False,
        )

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


# Video-relative presentation context

_VIDEO_PRESENTATION = ContextVar("video_presentation", default=False)

VIDEO_NODE_TIME_RANGE_DESC = 'Video-relative HH:MM:SS/HH:MM:SS, e.g. "00:01:00/00:02:00".'


def is_video_presentation() -> bool:
    return _VIDEO_PRESENTATION.get()


@contextmanager
def video_presentation(enabled: bool = True) -> Iterator[None]:
    token = _VIDEO_PRESENTATION.set(enabled)
    try:
        yield
    finally:
        _VIDEO_PRESENTATION.reset(token)


def video_seconds(value: Any) -> float:
    parts = str(value).split(":")
    if len(parts) == 3:
        hours, minutes, seconds = map(float, parts)
        if (
            hours < 0
            or not hours.is_integer()
            or not minutes.is_integer()
            or not 0 <= minutes < 60
            or not 0 <= seconds < 60
        ):
            raise ValueError("Video time must be HH:MM:SS from video start")
        return hours * 3600 + minutes * 60 + seconds
    if len(parts) == 1:
        return float(value)
    raise ValueError("Video time must be HH:MM:SS from video start")


def format_video_time(start: Any, end: Any = None) -> str:
    def _clock(value: Any) -> str:
        seconds = round(video_seconds(value))
        hours, seconds = divmod(seconds, 3600)
        minutes, seconds = divmod(seconds, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    first = _clock(start)
    last = _clock(end) if end is not None else first
    return first if first == last else f"{first}–{last}"


def convert_video_time_range(value: str) -> str:
    start, end = value.split("/")
    return f"{video_seconds(start)}/{video_seconds(end)}"
