"""Hybrid BM25 and dense text retrieval, FAISS scoring and Event filters."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from evamm.common.utils import (
    read_json,
    retrieval_note_id,
    write_json,
)
from evamm.memory.schema import validate_memory

from .config import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    EMBEDDING_INSTRUCTION,
    INDEX_BATCH_SIZE,
)
from .evidence import event_intervals, event_semantics, person_search_text

if TYPE_CHECKING:
    from .encoder import LocalQwenVLEmbedder

Vector = list[float]

# Nested Evidence Note index & hybrid BM25 + dense fusion


def index_nested_evidence_note_memory(
    memory: Mapping[str, Any], *, memory_sha256: str
) -> dict[str, Any]:
    compact = "sources" not in memory
    sources = memory.get("sources", {})
    if not isinstance(sources, Mapping):
        raise ValueError("nested Evidence Notes require a top-level sources catalog")
    records = []
    for event in memory.get("events", ()):
        if not isinstance(event, Mapping):
            continue
        event_id = str(event["id"])
        for index, item in enumerate(event.get("evidence_note", ())):
            if not isinstance(item, Mapping):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if compact:
                evidence_note_id = item.get("id")
                if not isinstance(evidence_note_id, str) or not evidence_note_id:
                    raise ValueError("compact Evidence Note is missing its stable ID")
                records.append({**item, "event_id": event_id, "text": text})
                continue
            evidence_note_id = retrieval_note_id(event_id, index, text, item.get("source_ids", ()))
            refs = list(dict.fromkeys(map(str, item.get("source_ids", ()))))
            context_refs = list(dict.fromkeys(map(str, item.get("context_source_ids", ()))))
            records.append(
                {
                    "id": evidence_note_id,
                    "event_id": event_id,
                    "text": text,
                    "source_ids": refs,
                    "context_source_ids": context_refs,
                    "source_status": (
                        "recovered"
                        if refs
                        and all(source_id in sources for source_id in [*refs, *context_refs])
                        else "unrecovered"
                    ),
                    **(
                        {
                            field: item[field]
                            for field in ("support_start_time", "support_end_time")
                            if item.get(field) is not None
                        }
                    ),
                    **({"time_refs": list(item["time_refs"])} if item.get("time_refs") else {}),
                }
            )
    if not records:
        raise ValueError("no nested Evidence Notes found; verify Event memory publication")
    return {
        "schema_version": "1.0",
        "memory_schema_version": memory.get("schema_version"),
        "memory_sha256": memory_sha256,
        "evidence_note": records,
        **({"sources": dict(sources)} if not compact else {}),
    }


_STOP_WORDS = set(
    "a an the and or of to in on at by for with from is are was were be been being "
    "do does did who what which when where why how i me my you your he she it its "
    "they them their s".split()
)

DENSE_WEIGHT = 0.7


def _minmax(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return {key: float(value > 0) for key, value in scores.items()}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


@dataclass
class HybridTextIndex:
    """Fuse dense and BM25 scores within each retrieval route's eligible scope."""

    documents: Mapping[str, Mapping[str, str]]

    def _bm25(self, kind: str, query: str, dense: Mapping[str, float]) -> dict[str, float]:
        tokens = sorted({word.casefold() for word in re.findall(r"[^\W_]+", query)} - _STOP_WORDS)
        if not tokens:
            return {}
        documents = self.documents[kind]
        # Provisional Events have dense vectors only.
        selected = [(key, documents[key]) for key in dense if key in documents]
        if not selected:
            return {}
        match = " OR ".join(f'"{word}"' for word in tokens)
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE VIRTUAL TABLE documents USING fts5("
                "id UNINDEXED, text, tokenize='porter unicode61')"
            )
            db.executemany("INSERT INTO documents VALUES (?, ?)", selected)
            rows = db.execute(
                "SELECT id, bm25(documents) FROM documents WHERE documents MATCH ?", (match,)
            )
            return {item_id: -score for item_id, score in rows}

    def fuse(self, kind: str, query: str, dense: Mapping[str, float]) -> dict[str, float]:
        if not dense:
            return {}
        sparse = self._bm25(kind, query, dense)
        # Normalize both scores over the same candidates, using zero for missing BM25 hits.
        dense_scores = _minmax(dense)
        sparse_scores = _minmax({key: sparse.get(key, 0.0) for key in dense})
        return {
            key: DENSE_WEIGHT * dense_scores[key] + (1 - DENSE_WEIGHT) * sparse_scores[key]
            for key in dense
        }


# Event filter index


def _axis(rows):
    ordered = sorted(rows)
    return tuple(value for value, _ in ordered), tuple(key for _, key in ordered)


def _before(axis, boundary, *, inclusive=False):
    values, ids = axis
    position = (bisect_right if inclusive else bisect_left)(values, boundary)
    return set(ids[:position])


def _after(axis, boundary, *, inclusive=False):
    values, ids = axis
    position = (bisect_left if inclusive else bisect_right)(values, boundary)
    return set(ids[position:])


class EventFilterIndex:
    def __init__(self, events, parse_time, *, offset=0):
        self.ids = frozenset(events)
        self.order = {eid: offset + i for i, eid in enumerate(events)}
        starts, ends, available = [], [], []
        self.interval_events = []
        self.words, self.characters, self.names, self.text = {}, {}, {}, {}
        for eid, event in events.items():
            for start, end in event_intervals(event, parse_time):
                row = len(self.interval_events)
                self.interval_events.append(eid)
                starts.append((start, row))
                ends.append((end, row))
            try:
                available.append((parse_time(event.get("available_at", event["end_time"])), eid))
            except (TypeError, ValueError):
                pass  # Invalid availability remains unavailable at a query cutoff.
            text = person_search_text(event)
            self.text[eid] = text
            for word in set(re.findall(r"\w+", text)):
                self.words.setdefault(word, set()).add(eid)
            for char in set(re.findall(r"[\u3400-\u9fff]", text)):
                self.characters.setdefault(char, set()).add(eid)
            for person in event.get("people", ()):
                self.names.setdefault(str(person).casefold(), set()).add(eid)
        self.starts, self.ends, self.available = map(_axis, (starts, ends, available))
        self.parse_time = parse_time

    def available_ids(self, cutoff):
        return self.ids if cutoff is None else _before(self.available, cutoff, inclusive=True)

    def _event_ids(self, interval_ids):
        return {self.interval_events[index] for index in interval_ids}

    def _boundaries(self, anchor, *, direction):
        if isinstance(anchor, Mapping):
            return [
                start if direction == "BEFORE" else end
                for start, end in event_intervals(anchor, self.parse_time)
            ]
        return [anchor]

    def _overlap_intervals(self, start, end):
        return _before(self.starts, end) & _after(self.ends, start)

    def select(self, time_range=None, *, before=None, after=None, overlap=None):
        # Intersect temporal constraints at the *interval* level. Otherwise an
        # Event could satisfy time_range via ref_time but AFTER via source time,
        # even though neither individual time position satisfies both.
        temporal = []
        if time_range is not None:
            temporal.append(self._overlap_intervals(*time_range))
        if overlap is not None:
            anchors = (
                event_intervals(overlap, self.parse_time)
                if isinstance(overlap, Mapping)
                else [overlap]
            )
            temporal.append(
                set().union(*(self._overlap_intervals(start, end) for start, end in anchors))
            )
        if before is not None:
            temporal.append(
                set().union(
                    *(
                        _before(self.ends, boundary, inclusive=True)
                        for boundary in self._boundaries(before, direction="BEFORE")
                    )
                )
            )
        if after is not None:
            temporal.append(
                set().union(
                    *(
                        _after(self.starts, boundary, inclusive=True)
                        for boundary in self._boundaries(after, direction="AFTER")
                    )
                )
            )
        if temporal:
            temporal.sort(key=len)
            selected = self._event_ids(temporal[0].intersection(*temporal[1:]))
        else:
            selected = set(self.ids)
        # A single Event may have multiple time positions, but cannot be its
        # own BEFORE/AFTER/OVERLAP neighbor.
        for anchor in (before, after, overlap):
            if isinstance(anchor, Mapping) and anchor.get("id") is not None:
                selected.discard(str(anchor["id"]))
        return frozenset(selected)

    def people_ids(self, person):
        person = person.casefold()
        chinese = set(re.findall(r"[\u3400-\u9fff]", person))
        terms = chinese or set(re.findall(r"\w+", person))
        postings = self.characters if chinese else self.words
        candidates = [postings.get(term, set()) for term in terms]
        candidates.sort(key=len)
        ids = candidates[0].intersection(*candidates[1:]) if candidates else self.ids
        pattern = None if chinese else re.compile(r"(?<!\w)" + re.escape(person) + r"(?!\w)")
        return frozenset(self.names.get(person, ())) | frozenset(
            eid
            for eid in ids
            if person and (person in self.text[eid] if chinese else pattern.search(self.text[eid]))
        )


# Dense FAISS index & vector resource preparation


def event_document(event: dict[str, Any]) -> str:
    """Embed Event-level meaning; retrieve fine-grained evidence_note separately."""

    summary, _ = event_semantics(event)
    return summary.strip()


def load_text_index(
    path: Path, memory: Mapping[str, Any], memory_sha256: str, embedding_model: str | Path
) -> dict[str, Any]:
    """Check cache identity here. FAISS checks vector IDs and shape when building its matrix."""
    index = read_json(path)
    expected = {
        "memory_sha256": memory_sha256,
        "memory_schema_version": memory["schema_version"],
        "model": str(embedding_model),
        "embedding_backend": "qwen3-vl",
        "dimensions": EMBEDDING_DIM,
        "instruction": EMBEDDING_INSTRUCTION,
    }
    for key, value in expected.items():
        if index.get(key) != value:
            raise ValueError(f"{path}: {key} differs from the current run. Rebuild the text index.")
    if index.get("evidence_note_document_mode", "raw") != "raw":
        raise ValueError(f"{path}: expected raw Evidence Notes")
    notes = index_nested_evidence_note_memory(memory, memory_sha256=memory_sha256)
    if index["evidence_note_memory"]["evidence_note"] != notes["evidence_note"]:
        raise ValueError(f"{path}: Evidence Notes differ from the current memory")
    return index


def cosine(left: Vector, right: Vector) -> float:
    if not left or not right:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _dense_backend():
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS retrieval requires faiss-cpu. Install project dependencies with uv sync."
        ) from exc
    return faiss, np


@dataclass(frozen=True)
class FaissDenseIndex:
    """Read-only exact inner-product index with canonical ID/row mapping."""

    ids: tuple[str, ...]
    row_by_id: Mapping[str, int]
    dimensions: int
    index: Any

    @classmethod
    def build(
        cls,
        ids: Sequence[str],
        vectors: Mapping[str, Sequence[float]],
        *,
        dimensions: int,
    ) -> FaissDenseIndex:
        faiss, np = _dense_backend()
        ordered_ids = tuple(str(value) for value in ids)
        if len(set(ordered_ids)) != len(ordered_ids):
            raise ValueError("duplicate IDs in dense index")
        if set(vectors) != set(ordered_ids):
            missing = sorted(set(ordered_ids) - set(vectors))
            extra = sorted(set(vectors) - set(ordered_ids))
            raise ValueError(
                "dense index IDs do not match canonical memory IDs: "
                f"missing={missing}, extra={extra}"
            )
        matrix = (
            np.asarray(
                [vectors[item_id] for item_id in ordered_ids],
                dtype="float32",
            )
            if ordered_ids
            else np.empty((0, dimensions), dtype="float32")
        )
        if matrix.shape != (len(ordered_ids), dimensions):
            raise ValueError("dense index matrix has unexpected shape")
        if not np.isfinite(matrix).all():
            raise ValueError("dense index contains non-finite vectors")
        if ordered_ids:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            nonzero = norms[:, 0] > 0
            matrix[nonzero] /= norms[nonzero]
        index = faiss.IndexFlatIP(dimensions)
        if ordered_ids:
            index.add(matrix)
        return cls(
            ids=ordered_ids,
            row_by_id={item_id: row for row, item_id in enumerate(ordered_ids)},
            dimensions=dimensions,
            index=index,
        )

    def score_subset(
        self,
        query: Sequence[float],
        item_ids: Sequence[str],
    ) -> dict[str, float]:
        if not item_ids:
            return {}
        faiss, np = _dense_backend()
        requested = [str(value) for value in item_ids]
        unknown = [value for value in requested if value not in self.row_by_id]
        if unknown:
            raise KeyError(f"unknown dense-index ID {unknown[0]!r}")
        query_array = np.asarray(query, dtype="float32").reshape(1, -1)
        if query_array.shape[1] != self.dimensions:
            raise ValueError("query vector dimension does not match dense index")
        query_array = np.ascontiguousarray(query_array)
        norm = float(np.linalg.norm(query_array))
        if norm:
            query_array /= norm
        labels = np.ascontiguousarray(
            [[self.row_by_id[value] for value in requested]],
            dtype="int64",
        )
        distances = np.empty(labels.shape, dtype="float32")
        self.index.compute_distance_subset(
            1,
            faiss.swig_ptr(query_array),
            len(requested),
            faiss.swig_ptr(distances),
            faiss.swig_ptr(labels),
        )
        return {item_id: float(score) for item_id, score in zip(requested, distances[0])}


# Event & Evidence Note text index builder


def build_embedding_index(
    memory: dict[str, Any],
    memory_sha: str,
    *,
    embedding_model: Path | str,
    embedder: LocalQwenVLEmbedder,
    batch_size: int = INDEX_BATCH_SIZE,
) -> dict[str, Any]:
    """Embed Event summaries and Evidence Notes in their canonical storage order."""
    evidence = index_nested_evidence_note_memory(memory, memory_sha256=memory_sha)
    events = memory["events"]
    notes = evidence["evidence_note"]
    docs = [event_document(event) for event in events] + [note["text"] for note in notes]
    vectors = embedder.encode_documents(docs, batch_size=batch_size)
    return {
        "memory_schema_version": memory["schema_version"],
        "memory_sha256": memory_sha,
        "model": str(embedding_model),
        "embedding_backend": "qwen3-vl",
        "instruction": EMBEDDING_INSTRUCTION,
        "dimensions": EMBEDDING_DIM,
        "event_vectors": dict(
            zip((event["id"] for event in events), vectors[: len(events)], strict=True)
        ),
        "evidence_note_vectors": dict(
            zip((note["id"] for note in notes), vectors[len(events) :], strict=True)
        ),
        "evidence_note_memory": evidence,
    }


def ensure_text_index(
    memory_path: Path,
    *,
    output: Path,
    embedding_model: Path | str = DEFAULT_EMBEDDING_MODEL,
    embedder: LocalQwenVLEmbedder,
) -> Path:
    """Reuse the index only if it matches the current memory and encoder."""
    raw = memory_path.read_bytes()
    memory = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    if output.is_file():
        try:
            index = load_text_index(output, memory, sha, embedding_model)
            for key, rows in (
                ("event_vectors", memory["events"]),
                ("evidence_note_vectors", index["evidence_note_memory"]["evidence_note"]),
            ):
                vectors = index[key]
                if len(vectors) != len(rows) or any(
                    len(vectors[row["id"]]) != EMBEDDING_DIM for row in rows
                ):
                    raise ValueError(f"Invalid {key}")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Rebuilding {output}: {exc}", flush=True)
        else:
            return output
    validate_memory(memory)
    payload = build_embedding_index(
        memory,
        sha,
        embedding_model=embedding_model,
        embedder=embedder,
    )
    write_json(output, payload, compact=True)
    print(output, flush=True)
    return output
