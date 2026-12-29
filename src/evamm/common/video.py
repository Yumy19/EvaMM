"""Video inventory, timestamp alignment, transient sampling, and decoding."""

from __future__ import annotations

import atexit
import hashlib
import math
import multiprocessing as mp
import re
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from .utils import (
    add_seconds,
    format_axis_time,
    frame_locator,
    parse_frame_locator,
    parse_memory_axis_time as parse_axis_time,
    parse_memory_timestamp as parse_timestamp,
    seconds_between,
    video_locator,
)

_VIDEO_IO_CONCURRENCY = 2
_VIDEO_IO_TIMEOUT_MSEC = 15_000
_VIDEO_IO_MAX_ATTEMPTS = 3
_VIDEO_IO_SEMAPHORE = threading.BoundedSemaphore(_VIDEO_IO_CONCURRENCY)
_VIDEO_CAPTURE_SLOT_WAIT_SECONDS = 20.0
_VIDEO_WORKER_QUEUE_WAIT_SECONDS = 20.0
_VIDEO_IO_TIMEOUT_SECONDS = _VIDEO_IO_TIMEOUT_MSEC / 1000.0


@contextmanager
def _video_capture(cv2: Any, path: Path) -> Iterator[Any]:
    """Bound FFmpeg I/O without any unbounded semaphore wait."""
    if not _VIDEO_IO_SEMAPHORE.acquire(timeout=_VIDEO_CAPTURE_SLOT_WAIT_SECONDS):
        raise RuntimeError(
            f"video capture slot timed out after {_VIDEO_CAPTURE_SLOT_WAIT_SECONDS:.1f}s: {path}"
        )
    capture = None
    try:
        capture = cv2.VideoCapture(
            str(path),
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                _VIDEO_IO_TIMEOUT_MSEC,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                _VIDEO_IO_TIMEOUT_MSEC,
            ],
        )
        yield capture
    finally:
        if capture is not None:
            capture.release()
        _VIDEO_IO_SEMAPHORE.release()


@dataclass(frozen=True)
class VideoClip:
    path: Path
    relative_path: str
    start_time: float
    end_time: float
    time_axis: str = "day_relative"
    timezone: str = "+00:00"


@dataclass(frozen=True)
class SampledFrame:
    frame_id: str
    relative_video_path: str
    source_time: str
    offset_seconds: float
    jpeg: bytes
    sha256: str
    quality_score: float = 1.0
    change_score: float = 0.0
    selection_reason: str = "uniform"
    sampling_span_id: str | None = None
    parent_event_id: str | None = None
    provenance_type: str = "caption_visual"

    def manifest_record(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "video_path": self.relative_video_path,
            "source_time": self.source_time,
            "timestamp": self.offset_seconds,
            "sha256": self.sha256,
            "quality_score": round(self.quality_score, 6),
            "change_score": round(self.change_score, 6),
            "selection_reason": self.selection_reason,
            "sampling_span_id": self.sampling_span_id,
            "parent_event_id": self.parent_event_id,
            "provenance_type": self.provenance_type,
        }


@dataclass(frozen=True)
class VisualSignal:
    jpeg: bytes
    descriptor: Any
    quality_score: float
    usable: bool
    sharpness: float = 0.0


class VisualSignalAnalyzer(Protocol):
    def analyze(self, jpeg: bytes, max_side: int) -> VisualSignal: ...

    def change(self, left: VisualSignal, right: VisualSignal) -> float: ...


def _decode_many_jpegs_once(
    cv2: Any,
    video_path: Path,
    offsets_seconds: list[float],
    jpeg_quality: int,
) -> list[bytes]:
    """Decode one clip inside the caller supplied OpenCV module."""

    with _video_capture(cv2, video_path) as capture:
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise RuntimeError(f"video reports an invalid frame rate: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        last_available_frame = frame_count - 1 if frame_count > 0 else None
        ordered = sorted(enumerate(offsets_seconds), key=lambda item: (item[1], item[0]))
        target_frames = []
        for _, offset in ordered:
            target = max(0, int(round(offset * fps)))
            if last_available_frame is not None:
                target = min(target, last_available_frame)
            target_frames.append(target)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, target_frames[0]):
            raise RuntimeError(f"cannot seek video: {video_path}")
        next_frame_index = int(round(capture.get(cv2.CAP_PROP_POS_FRAMES)))
        encoded_by_original_index: list[bytes | None] = [None] * len(ordered)
        last_frame = None
        last_decoded_index = -1
        last_encoded_index: int | None = None
        last_encoded_jpeg: bytes | None = None
        for (original_index, offset_seconds), target_frame in zip(ordered, target_frames):
            while last_decoded_index < target_frame:
                ok = capture.grab()
                if not ok:
                    raise RuntimeError(f"cannot decode {video_path} at {offset_seconds:.3f}s")
                last_decoded_index = next_frame_index
                next_frame_index += 1
                if last_decoded_index == target_frame:
                    ok, last_frame = capture.retrieve()
                    if not ok or last_frame is None:
                        raise RuntimeError(f"cannot retrieve {video_path} at {offset_seconds:.3f}s")
            frame = last_frame
            if frame is None:
                raise RuntimeError(f"cannot decode {video_path} at {offset_seconds:.3f}s")
            if target_frame != last_encoded_index:
                ok, encoded = cv2.imencode(
                    ".jpg",
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                )
                if not ok:
                    raise RuntimeError(f"cannot encode JPEG from {video_path}")
                last_encoded_index = target_frame
                last_encoded_jpeg = encoded.tobytes()
            encoded_by_original_index[original_index] = last_encoded_jpeg
        if any(item is None for item in encoded_by_original_index):
            raise RuntimeError(f"decoder did not fill every requested frame: {video_path}")
        return [item for item in encoded_by_original_index if item is not None]


def _video_duration_once(cv2: Any, video_path: Path) -> float | None:
    with _video_capture(cv2, video_path) as capture:
        if not capture.isOpened():
            return None
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or frames <= 0:
            return None
        return frames / fps


def _video_decode_worker_main(connection: Any) -> None:
    """Isolate OpenCV so blocked filesystem reads can be terminated."""
    try:
        import cv2

        cv2.setNumThreads(1)
    except BaseException as exc:
        try:
            connection.send(("error", type(exc).__name__, str(exc)))
        except BaseException:
            pass
        return
    while True:
        try:
            request = connection.recv()
        except (EOFError, OSError):
            return
        if request is None:
            return
        command, raw_path, offsets, jpeg_quality = request
        try:
            path = Path(raw_path)
            if command == "decode":
                result = _decode_many_jpegs_once(cv2, path, list(offsets), int(jpeg_quality))
            elif command == "duration":
                result = _video_duration_once(cv2, path)
            else:
                raise RuntimeError(f"unknown video worker command: {command}")
            connection.send(("ok", result))
        except BaseException as exc:  # return ordinary decoder failures to retry
            try:
                connection.send(("error", type(exc).__name__, str(exc)))
            except BaseException:
                return


class _VideoDecodeWorker:
    def __init__(self, context: Any, index: int) -> None:
        self._context = context
        self._index = index
        self._lock = threading.Lock()
        self._process: Any | None = None
        self._connection: Any | None = None

    def _ensure_started(self) -> Any:
        if self._process is not None and self._process.is_alive():
            return self._connection
        self._stop_unlocked()
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_video_decode_worker_main,
            args=(child,),
            name=f"memory-video-decode-{self._index}",
            daemon=True,
        )
        process.start()
        child.close()
        self._process = process
        self._connection = parent
        return parent

    def _stop_unlocked(self) -> None:
        connection = self._connection
        process = self._process
        self._connection = None
        self._process = None
        if connection is not None:
            try:
                connection.send(None)
            except (EOFError, OSError):
                pass
            try:
                connection.close()
            except OSError:
                pass
        if process is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                try:
                    process.kill()
                except OSError:
                    pass
                process.join(timeout=0.2)

    def stop(self) -> None:
        # Shutdown must not hang behind a caller that is already timing out.
        if not self._lock.acquire(timeout=1.0):
            return
        try:
            self._stop_unlocked()
        finally:
            self._lock.release()

    def call(
        self,
        command: str,
        video_path: Path,
        offsets_seconds: list[float],
        jpeg_quality: int,
    ) -> Any:
        if not self._lock.acquire(timeout=_VIDEO_WORKER_QUEUE_WAIT_SECONDS):
            raise RuntimeError(
                f"video decoder worker queue timed out after "
                f"{_VIDEO_WORKER_QUEUE_WAIT_SECONDS:.1f}s: {video_path}"
            )
        try:
            connection = self._ensure_started()
            try:
                connection.send((command, str(video_path), offsets_seconds, int(jpeg_quality)))
                if not connection.poll(_VIDEO_IO_TIMEOUT_SECONDS):
                    self._stop_unlocked()
                    raise RuntimeError(
                        f"video decode timed out after {_VIDEO_IO_TIMEOUT_SECONDS:.1f}s: "
                        f"{video_path}"
                    )
                response = connection.recv()
            except (EOFError, OSError) as exc:
                self._stop_unlocked()
                raise RuntimeError(f"video decoder worker failed for {video_path}: {exc}") from exc
            if not isinstance(response, tuple) or not response:
                raise RuntimeError(f"video decoder returned an invalid response: {video_path}")
            if response[0] == "ok":
                return response[1]
            detail = response[2] if len(response) > 2 else "unknown decoder error"
            raise RuntimeError(detail)
        finally:
            self._lock.release()


class _VideoDecodeService:
    def __init__(self) -> None:
        context = mp.get_context("spawn")
        self._workers = [
            _VideoDecodeWorker(context, index) for index in range(_VIDEO_IO_CONCURRENCY)
        ]
        self._selection_lock = threading.Lock()
        self._next_worker = 0

    def _worker(self) -> _VideoDecodeWorker:
        with self._selection_lock:
            worker = self._workers[self._next_worker]
            self._next_worker = (self._next_worker + 1) % len(self._workers)
            return worker

    def decode(
        self, video_path: Path, offsets_seconds: list[float], jpeg_quality: int
    ) -> list[bytes]:
        return self._worker().call("decode", video_path, offsets_seconds, jpeg_quality)

    def duration(self, video_path: Path) -> float | None:
        return self._worker().call("duration", video_path, [], 0)

    def close(self) -> None:
        for worker in self._workers:
            worker.stop()


_VIDEO_DECODE_SERVICE: _VideoDecodeService | None = None
_VIDEO_DECODE_SERVICE_LOCK = threading.Lock()


def _video_decode_service() -> _VideoDecodeService:
    global _VIDEO_DECODE_SERVICE
    with _VIDEO_DECODE_SERVICE_LOCK:
        if _VIDEO_DECODE_SERVICE is None:
            _VIDEO_DECODE_SERVICE = _VideoDecodeService()
        return _VIDEO_DECODE_SERVICE


def _close_video_decode_service() -> None:
    service = _VIDEO_DECODE_SERVICE
    if service is not None:
        service.close()


atexit.register(_close_video_decode_service)


def _prepare_jpeg(jpeg: bytes, max_side: int, quality: int = 82) -> tuple[Any, bytes]:
    """Return the decoded pixels and JPEG without re-encoding unchanged images."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - environment-specific
        raise RuntimeError("OpenCV and NumPy are required for JPEG resizing") from exc
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot decode JPEG")
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1.0:
        return image, jpeg
    image = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise ValueError("cannot encode resized JPEG")
    return image, encoded.tobytes()


def resize_model_jpeg(jpeg: bytes, max_side: int, *, quality: int = 82) -> bytes:
    if max_side <= 0:
        return jpeg
    return _prepare_jpeg(jpeg, max_side, quality)[1]


class OpenCvVisualSignalAnalyzer:
    """Cheap transient image quality and novelty signals for candidate pruning."""

    def analyze(self, jpeg: bytes, max_side: int) -> VisualSignal:
        image, prepared_jpeg = _prepare_jpeg(jpeg, max_side)
        import cv2

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        exposure_score = max(0.0, 1.0 - abs(brightness - 127.5) / 127.5)
        sharpness_score = min(1.0, sharpness / 120.0)
        quality = 0.55 * sharpness_score + 0.45 * exposure_score
        usable = 8.0 <= brightness <= 247.0 and sharpness >= 8.0
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        return VisualSignal(
            jpeg=prepared_jpeg,
            descriptor=(hist, thumb),
            quality_score=quality,
            usable=usable,
            sharpness=sharpness,
        )

    def change(self, left: VisualSignal, right: VisualSignal) -> float:
        import cv2
        import numpy as np

        left_hist, left_thumb = left.descriptor
        right_hist, right_thumb = right.descriptor
        histogram_change = float(cv2.compareHist(left_hist, right_hist, cv2.HISTCMP_BHATTACHARYYA))
        pixel_change = float(
            np.mean(np.abs(left_thumb.astype(np.float32) - right_thumb.astype(np.float32))) / 255.0
        )
        return min(1.0, max(histogram_change, pixel_change * 1.8))


class FrameDecoder(Protocol):
    def decode_jpeg(self, video_path: Path, offset_seconds: float) -> bytes: ...


class OpenCvFrameDecoder:
    """Decode transient JPEGs from source videos."""

    def __init__(
        self,
        jpeg_quality: int = 88,
        *,
        isolated: bool | None = None,
    ) -> None:
        self.jpeg_quality = jpeg_quality
        self.isolated = isolated

    def decode_jpeg(self, video_path: Path, offset_seconds: float) -> bytes:
        return self.decode_many_jpegs(video_path, [offset_seconds])[0]

    def decode_many_jpegs(self, video_path: Path, offsets_seconds: list[float]) -> list[bytes]:
        """Decode ordered timestamps with one seek and a sequential frame scan."""
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "OpenCV is required for video decoding; install project dependencies with `uv sync` or `pip install -e .`."
            ) from exc
        if not offsets_seconds:
            return []
        use_isolated = self.isolated if self.isolated is not None else video_path.exists()
        attempts_left = _VIDEO_IO_MAX_ATTEMPTS
        while True:
            try:
                if use_isolated:
                    return _video_decode_service().decode(
                        video_path, offsets_seconds, self.jpeg_quality
                    )
                return _decode_many_jpegs_once(cv2, video_path, offsets_seconds, self.jpeg_quality)
            except RuntimeError:
                attempts_left -= 1
                if attempts_left <= 0:
                    raise


def decode_many_jpegs(
    decoder: FrameDecoder, video_path: Path, offsets_seconds: list[float]
) -> list[bytes]:
    if not offsets_seconds:
        return []
    batch_decoder = getattr(decoder, "decode_many_jpegs", None)
    if callable(batch_decoder):
        return list(batch_decoder(video_path, offsets_seconds))
    return [decoder.decode_jpeg(video_path, offset) for offset in offsets_seconds]


def _clock_from_filename(
    path: Path,
    scope_day: str,
    timezone: str,
    subject_id: str = "A1_JAKE",
    time_axis: str = "day_relative",
) -> float:
    pattern = re.compile(
        rf"{re.escape(scope_day)}_{re.escape(subject_id)}_"
        r"(?P<hms>\d{6})(?P<centis>\d{2})\.mp4$"
    )
    match = pattern.search(path.name)
    if not match:
        raise ValueError(f"unrecognized EgoLife video filename: {path.name}")
    hms = match["hms"]
    centis = int(match["centis"])
    clock = f"{hms[:2]}:{hms[2:4]}:{hms[4:6]}.{centis:02}"
    timestamp = parse_axis_time(f"{scope_day}T{clock}{timezone}", "day_relative")
    if time_axis == "video_relative":
        origin = parse_axis_time(f"{scope_day}T00:00:00{timezone}", "day_relative")
        return float(timestamp) - float(origin)
    return timestamp


@lru_cache(maxsize=8192)
def video_duration_seconds(path: Path) -> float | None:
    """Return cached source duration while sharing the bounded FFmpeg I/O pool."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - inventory remains filename-compatible
        return None
    if path.exists():
        try:
            return _video_decode_service().duration(path)
        except RuntimeError:
            return None
    return _video_duration_once(cv2, path)


def inventory_clips(
    video_dir: Path,
    data_dir: Path,
    scope_day: str,
    timezone: str,
    start: float,
    end: float,
    max_files: int | None,
    *,
    time_axis: str = "day_relative",
) -> list[VideoClip]:
    subject_id = video_dir.parent.name
    candidates = sorted(video_dir.glob(f"{scope_day}_{subject_id}_*.mp4"))
    starts = [
        (
            path,
            _clock_from_filename(
                path,
                scope_day,
                timezone,
                subject_id=subject_id,
                time_axis=time_axis,
            ),
        )
        for path in candidates
    ]
    selected: list[VideoClip] = []
    for index, (path, clip_start) in enumerate(starts):
        next_start = (
            starts[index + 1][1] if index + 1 < len(starts) else add_seconds(clip_start, 30)
        )
        # Infer 30-second clip intervals from EgoLife filenames without decoding.
        clip_end = min(next_start, add_seconds(clip_start, 30))
        if clip_start >= end or clip_end <= start:
            continue
        if clip_start < end and clip_end > start:
            selected.append(
                VideoClip(
                    path=path,
                    relative_path=path.relative_to(data_dir).as_posix(),
                    start_time=clip_start,
                    end_time=clip_end,
                    time_axis=time_axis,
                    timezone=timezone,
                )
            )
    if max_files is not None and len(selected) > max_files:
        raise ValueError(
            f"selected {len(selected)} video files, exceeding max_video_files={max_files}"
        )
    if not selected:
        raise ValueError("no video files overlap the configured interval")
    return selected


def clip_for_time(clips: list[VideoClip], timestamp: float) -> VideoClip:
    for clip in clips:
        if clip.start_time <= timestamp < clip.end_time:
            return clip
    if timestamp == clips[-1].end_time:
        return clips[-1]
    raise ValueError(f"no source video covers {timestamp}")


def attach_raw_locators(captions: list[dict[str, Any]], clips: list[VideoClip]) -> None:
    for caption in captions:
        # Keep original annotation times and restrict locators to available footage.
        timestamp = max(
            parse_axis_time(caption["start_time"], clips[0].time_axis), clips[0].start_time
        )
        if timestamp >= clips[-1].end_time:
            timestamp = add_seconds(clips[-1].end_time, -0.000001)
        try:
            clip = clip_for_time(clips, timestamp)
        except ValueError:
            caption_end = parse_axis_time(caption["end_time"], clips[0].time_axis)
            caption_start = parse_axis_time(caption["start_time"], clips[0].time_axis)
            overlapping = [
                candidate
                for candidate in clips
                if candidate.start_time < caption_end and candidate.end_time > caption_start
            ]
            if overlapping:
                clip = min(overlapping, key=lambda candidate: candidate.start_time)
                timestamp = max(timestamp, clip.start_time)
            else:
                choices: list[tuple[float, float, VideoClip]] = []
                for candidate in clips:
                    before = add_seconds(candidate.end_time, -0.000001)
                    after = candidate.start_time
                    choices.extend(
                        [
                            (abs(seconds_between(timestamp, before)), before, candidate),
                            (abs(seconds_between(timestamp, after)), after, candidate),
                        ]
                    )
                _, timestamp, clip = min(
                    choices, key=lambda item: (item[0], item[1], item[2].relative_path)
                )
        offset = max(0.0, seconds_between(timestamp, clip.start_time))
        caption["source_video"] = clip.relative_path
        caption["source_offset"] = round(offset, 3)
        caption["raw_ptr"] = video_locator(clip.relative_path, offset)


def _sample_jpeg(jpeg: bytes, max_side: int, analyzer: VisualSignalAnalyzer | None) -> bytes:
    if analyzer is not None:
        return analyzer.analyze(jpeg, max_side).jpeg
    return resize_model_jpeg(jpeg, max_side)


def sample_boundary_frames(
    clips: list[VideoClip],
    interval_start: float,
    interval_end: float,
    decoder: FrameDecoder,
    *,
    candidate_max_side: int = 512,
    analyzer: VisualSignalAnalyzer | None = None,
) -> dict[str, SampledFrame]:
    """Decode exact head/tail frames and prepare them at model input resolution."""

    targets: list[tuple[str, float, VideoClip]] = []
    head = next(
        (clip for clip in clips if clip.start_time <= interval_start < clip.end_time),
        None,
    )
    if head is not None:
        targets.append(("head", interval_start, head))

    tail_time = add_seconds(interval_end, -0.000001)
    tail = next(
        (clip for clip in reversed(clips) if clip.start_time <= tail_time < clip.end_time),
        None,
    )
    if tail is not None:
        targets.append(("tail", tail_time, tail))

    grouped: dict[Path, list[tuple[str, float, VideoClip, float]]] = {}
    for role, timestamp, clip in targets:
        offset = max(0.0, seconds_between(timestamp, clip.start_time))
        grouped.setdefault(clip.path, []).append((role, timestamp, clip, offset))

    result: dict[str, SampledFrame] = {}
    for path, rows in grouped.items():
        jpegs = decode_many_jpegs(decoder, path, [row[3] for row in rows])
        for (role, timestamp, clip, offset), jpeg in zip(rows, jpegs):
            prepared = _sample_jpeg(jpeg, candidate_max_side, analyzer)
            result[role] = SampledFrame(
                frame_id=frame_locator(clip.relative_path, offset),
                relative_video_path=clip.relative_path,
                source_time=str(format_axis_time(timestamp, clip.time_axis, clip.timezone)),
                offset_seconds=round(offset, 6),
                jpeg=prepared,
                sha256=hashlib.sha256(prepared).hexdigest(),
                selection_reason=f"boundary_{role}",
                sampling_span_id="boundary",
                provenance_type="boundary",
            )
    return result


def sample_frames(
    clips: list[VideoClip],
    interval_start: float,
    interval_end: float,
    count: int,
    decoder: FrameDecoder,
    *,
    candidate_max_side: int = 512,
    analyzer: VisualSignalAnalyzer | None = None,
) -> list[SampledFrame]:
    spans = [
        (max(interval_start, clip.start_time), min(interval_end, clip.end_time), clip)
        for clip in clips
        if max(interval_start, clip.start_time) < min(interval_end, clip.end_time)
    ]
    covered_seconds = sum(seconds_between(end, start) for start, end, _ in spans)
    if covered_seconds <= 0 or count <= 0:
        return []
    positions = [covered_seconds * (index + 0.5) / count for index in range(count)]
    frames: list[SampledFrame] = []
    for position in positions:
        elapsed = 0.0
        timestamp = spans[-1][1]
        clip = spans[-1][2]
        for span_start, span_end, candidate in spans:
            span_seconds = seconds_between(span_end, span_start)
            if position < elapsed + span_seconds:
                timestamp = add_seconds(span_start, position - elapsed)
                clip = candidate
                break
            elapsed += span_seconds
        offset = seconds_between(timestamp, clip.start_time)
        jpeg = decoder.decode_jpeg(clip.path, offset)
        prepared = _sample_jpeg(jpeg, candidate_max_side, analyzer)
        frames.append(
            SampledFrame(
                frame_id=frame_locator(clip.relative_path, offset),
                relative_video_path=clip.relative_path,
                source_time=str(format_axis_time(timestamp, clip.time_axis, clip.timezone)),
                offset_seconds=round(offset, 3),
                jpeg=prepared,
                sha256=hashlib.sha256(prepared).hexdigest(),
            )
        )
    return frames


def _detect_adaptive_scenes(
    candidate_jpegs: list[bytes],
    *,
    candidate_max_side: int,
    candidate_fps: float,
    adaptive_threshold: float,
    min_content_val: float,
    adaptive_window_width: int,
) -> tuple[list[float], set[int]]:
    """Run PySceneDetect on the sampled frames and return delayed scene cuts.

    Detector frame indices are indices of the candidate stream (not source
    video frames). Repeating the final input only flushes its rolling window;
    no padded frames are returned as actual evidence.
    """
    import cv2
    import numpy as np
    from scenedetect import FrameTimecode, StatsManager
    from scenedetect.detectors import AdaptiveDetector

    detector = AdaptiveDetector(
        adaptive_threshold=adaptive_threshold,
        min_content_val=min_content_val,
        window_width=adaptive_window_width,
        min_scene_len=1,
    )
    stats = StatsManager()
    detector.stats_manager = stats
    scores: list[float] = []
    cut_indices: set[int] = set()
    final_image = None
    for index, jpeg in enumerate(candidate_jpegs):
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("cannot decode candidate JPEG for scene detection")
        height, width = image.shape[:2]
        scale = min(1.0, candidate_max_side / max(height, width))
        if scale < 1.0:
            image = cv2.resize(
                image,
                (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        frame_time = FrameTimecode(index, fps=float(candidate_fps))
        for cut in detector.process_frame(frame_time, image):
            cut_indices.add(cut.frame_num)
        value = stats.get_metrics(frame_time, ["content_val"])[0]
        scores.append(float(value or 0.0))
        final_image = image

    # Flush delayed cuts without adding the padded frames to the evidence.
    if final_image is not None:
        for offset in range(detector.window_width):
            index = len(candidate_jpegs) + offset
            for cut in detector.process_frame(
                FrameTimecode(index, fps=float(candidate_fps)), final_image
            ):
                cut_indices.add(cut.frame_num)
    return scores, {i for i in cut_indices if 0 < i < len(candidate_jpegs)}


def _scene_sample_indices(times: list[float], scene: range, min_spacing: float) -> list[int]:
    """Select up to five evenly spaced frames from one scene."""
    limit = 5
    spaced: list[int] = []
    for i in scene:
        if not spaced or times[i] - times[spaced[-1]] >= min_spacing:
            spaced.append(i)
    if len(spaced) <= limit:
        return spaced
    return [spaced[round(i * (len(spaced) - 1) / (limit - 1))] for i in range(limit)]


def adaptive_sample_frames(
    clips: list[VideoClip],
    interval_start: float,
    interval_end: float,
    decoder: FrameDecoder,
    *,
    candidate_max_side: int = 512,
    scene_uniform_fps: float = 2.0,
    adaptive_threshold: float = 3.0,
    min_content_val: float = 15.0,
    adaptive_window_width: int = 2,
) -> tuple[list[SampledFrame], list[dict[str, Any]]]:
    """Detect scenes per clip and sample uniformly within each scene."""
    if not math.isfinite(scene_uniform_fps) or scene_uniform_fps <= 0:
        raise ValueError("scene_uniform_fps must be finite and positive")
    step = 1.0 / scene_uniform_fps
    min_spacing = step - 1e-9
    last_selected: float | None = None
    selected: list[SampledFrame] = []
    manifests: list[dict[str, Any]] = []
    for clip in clips:
        start = max(interval_start, clip.start_time)
        end = min(interval_end, clip.end_time)
        if start >= end:
            continue
        count = max(1, int(math.ceil(seconds_between(end, start) * scene_uniform_fps)))
        timestamps = [
            min(
                add_seconds(end, -0.000001),
                add_seconds(start, (index + 0.5) * step),
            )
            for index in range(count)
        ]
        offsets = [
            max(0.0, seconds_between(timestamp, clip.start_time)) for timestamp in timestamps
        ]
        candidate_jpegs = decode_many_jpegs(decoder, clip.path, offsets)
        if len(candidate_jpegs) != len(offsets):
            raise RuntimeError(
                f"decoder returned {len(candidate_jpegs)} frames for {len(offsets)} offsets"
            )
        scene_scores, cut_indices = _detect_adaptive_scenes(
            candidate_jpegs,
            candidate_max_side=candidate_max_side,
            candidate_fps=scene_uniform_fps,
            adaptive_threshold=adaptive_threshold,
            min_content_val=min_content_val,
            adaptive_window_width=adaptive_window_width,
        )
        source_times = [str(format_axis_time(t, clip.time_axis, clip.timezone)) for t in timestamps]
        # Use the published timestamp precision for both spacing decisions.
        times = [parse_timestamp(t) for t in source_times]
        boundaries = [0, *sorted(cut_indices), count]
        for left, right in zip(boundaries, boundaries[1:]):
            span_id = f"visual_only:{len(manifests):05d}"
            frames = []
            for i in _scene_sample_indices(times, range(left, right), min_spacing):
                if last_selected is not None and times[i] - last_selected < min_spacing:
                    continue
                jpeg = resize_model_jpeg(candidate_jpegs[i], candidate_max_side)
                frame = SampledFrame(
                    frame_id=frame_locator(clip.relative_path, offsets[i]),
                    relative_video_path=clip.relative_path,
                    source_time=source_times[i],
                    offset_seconds=round(offsets[i], 3),
                    jpeg=jpeg,
                    sha256=hashlib.sha256(jpeg).hexdigest(),
                    change_score=scene_scores[i],
                    selection_reason="scene_uniform",
                    sampling_span_id=span_id,
                    provenance_type="visual_only",
                )
                last_selected = times[i]
                selected.append(frame)
                frames.append(frame.manifest_record())
            manifests.append(
                {
                    "span_id": span_id,
                    "parent_event_id": None,
                    "provenance_type": "visual_only",
                    "start_time": source_times[left],
                    "end_time": source_times[right - 1],
                    "candidate_count": right - left,
                    "selected_frames": frames,
                }
            )
    selected.sort(key=lambda frame: parse_timestamp(frame.source_time))
    manifests.sort(key=lambda row: parse_timestamp(row["start_time"]))
    return selected, manifests


# Model image resizing and evidence frame materialization


@dataclass(frozen=True)
class MaterializedFrame:
    """A decoded source frame and its raw-pointer timestamp."""

    frame_id: str
    jpeg: bytes
    timestamp: float


class EvidenceMaterializer:
    """Decode frame locators on demand without persisting image data."""

    def __init__(
        self,
        data_dir: Path,
        decoder: FrameDecoder | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.decoder = decoder or OpenCvFrameDecoder()

    def materialize_many(self, pointers: Sequence[str]) -> list[MaterializedFrame]:
        """Decode full frames by video, preserving the requested order."""
        grouped: dict[Path, list[tuple[int, float]]] = {}
        for index, pointer in enumerate(pointers):
            relative_video, timestamp = parse_frame_locator(pointer)
            grouped.setdefault(self._video_path(relative_video), []).append((index, timestamp))

        frames: dict[int, MaterializedFrame] = {}
        for video_path, entries in grouped.items():
            offsets = [timestamp for _, timestamp in entries]
            jpegs = decode_many_jpegs(self.decoder, video_path, offsets)
            for (index, timestamp), jpeg in zip(entries, jpegs, strict=True):
                frames[index] = MaterializedFrame(pointers[index], jpeg, timestamp)
        return [frames[i] for i in range(len(pointers))]

    def _video_path(self, relative_video: str) -> Path:
        video_path = self.data_dir / relative_video
        resolved_data_dir = self.data_dir.resolve()
        resolved = video_path.resolve()
        if resolved != resolved_data_dir and resolved_data_dir not in resolved.parents:
            raise ValueError("frame raw pointer resolves outside data_dir")
        return video_path
