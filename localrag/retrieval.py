"""Deterministic chunks, validated vectors and persistent exact cosine retrieval."""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

MAX_DOCUMENTS = 100
MAX_DOCUMENT_CHARS = 20000
MAX_CORPUS_CHARS = 200000
MAX_CHUNKS = 1000
MAX_INDEX_BYTES = 16_000_000


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _integer(value: Any, minimum: int, maximum: int, label: str) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label} must be an integer in [{minimum}, {maximum}]")
    return value


def validate_query(query: Any) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > 8192:
        raise ValueError("query must contain 1–8192 nonblank characters")
    return query


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    def __post_init__(self):
        if not isinstance(self.id, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.id):
            raise ValueError("document ID must be a bounded lowercase identifier")
        if not isinstance(self.title, str) or not self.title.strip() or len(self.title) > 120:
            raise ValueError("title must contain 1–120 nonblank characters")
        if (
            not isinstance(self.text, str)
            or not self.text.strip()
            or len(self.text) > MAX_DOCUMENT_CHARS
        ):
            raise ValueError("document text must contain 1–20000 nonblank characters")


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    text: str
    start: int
    end: int


def parse_documents(records: Any) -> list[Document]:
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_DOCUMENTS:
        raise ValueError("corpus must contain 1–100 document records")
    documents = []
    for record in records:
        if not isinstance(record, dict) or set(record) != {"id", "title", "text"}:
            raise ValueError("document schema requires exactly id, title and text")
        documents.append(Document(**record))
    _validate_documents(documents)
    return documents


def _validate_documents(documents: list[Document]) -> None:
    if not isinstance(documents, list) or not 1 <= len(documents) <= MAX_DOCUMENTS:
        raise ValueError("corpus must contain 1–100 documents")
    if any(not isinstance(document, Document) for document in documents):
        raise ValueError("expected validated Document objects")
    if len({document.id for document in documents}) != len(documents):
        raise ValueError("duplicate document IDs")
    if sum(len(document.text) for document in documents) > MAX_CORPUS_CHARS:
        raise ValueError("corpus exceeds total character limit")


def chunk_documents(
    documents: list[Document], chunk_size: int = 600, overlap: int = 80
) -> list[Chunk]:
    _validate_documents(documents)
    _integer(chunk_size, 32, 2000, "chunk_size")
    _integer(overlap, 0, chunk_size - 1, "overlap")
    result = []
    for document in sorted(documents, key=lambda doc: doc.id):
        start = 0
        while start < len(document.text):
            end = min(start + chunk_size, len(document.text))
            text = document.text[start:end]
            if text.strip():
                result.append(
                    Chunk(
                        id=f"{document.id}:{start:06d}-{end:06d}",
                        document_id=document.id,
                        title=document.title,
                        text=text,
                        start=start,
                        end=end,
                    )
                )
                if len(result) > MAX_CHUNKS:
                    raise ValueError("corpus produces more than 1000 chunks")
            if end == len(document.text):
                break
            start = end - overlap
    return result


def normalize_vectors(values: Any, dimension: int) -> np.ndarray:
    _integer(dimension, 1, 1024, "dimension")
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] != dimension:
        raise ValueError("encoder returned a nonnumeric or incompatible vector matrix")
    matrix = raw.astype(np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError("vectors must be finite")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("vectors must have finite nonzero norm")
    return matrix / norms


def _rank_rows(rows: list[dict], k: int, document_level: bool) -> list[dict]:
    _integer(k, 1, MAX_CHUNKS, "k")
    ranked = sorted(rows, key=lambda row: (-row["score"], row["chunk_id"]))
    if document_level:
        unique, seen = [], set()
        for row in ranked:
            if row["document_id"] not in seen:
                unique.append(row)
                seen.add(row["document_id"])
        ranked = unique
    return ranked[:k]


def _result(chunk: Chunk, score: float) -> dict:
    return {
        "chunk_id": chunk.id,
        "document_id": chunk.document_id,
        "title": chunk.title,
        "text": chunk.text,
        "start": chunk.start,
        "end": chunk.end,
        "score": score,
    }


def keyword_search(
    chunks: list[Chunk], query: str, k: int = 3, *, document_level: bool = False
) -> list[dict]:
    """Baseline: fraction of distinct lowercase alphanumeric query tokens present."""
    validate_query(query)
    _integer(k, 1, MAX_CHUNKS, "k")
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not terms:
        return []
    rows = []
    for chunk in chunks:
        tokens = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
        score = len(terms & tokens) / len(terms)
        if score > 0:
            rows.append(_result(chunk, score))
    return _rank_rows(rows, k, document_level)


class VectorIndex:
    def __init__(
        self,
        chunks: list[Chunk],
        vectors: np.ndarray,
        encoder,
        *,
        chunk_size: int = 600,
        overlap: int = 80,
    ):
        self.encoder = encoder
        self.dimension = _integer(encoder.dimension, 1, 1024, "dimension")
        identity = encoder.identity
        if (
            not isinstance(identity, dict)
            or type(identity.get("dimension")) is not int
            or identity.get("dimension") != self.dimension
        ):
            raise ValueError("encoder identity must specify its dimension")
        if len(canonical(identity)) > 8192:
            raise ValueError("encoder identity is too large")
        self.model_identity = json.loads(canonical(identity))
        self.chunk_size = _integer(chunk_size, 32, 2000, "chunk_size")
        self.overlap = _integer(overlap, 0, self.chunk_size - 1, "overlap")
        self.chunks = list(chunks)
        if not 1 <= len(self.chunks) <= MAX_CHUNKS:
            raise ValueError("index must contain 1–1000 chunks")
        ids = set()
        for chunk in self.chunks:
            if not isinstance(chunk, Chunk):
                raise ValueError("index contains an invalid chunk")
            Document(chunk.document_id, chunk.title, chunk.text)
            _integer(chunk.start, 0, MAX_DOCUMENT_CHARS - 1, "chunk start")
            _integer(chunk.end, chunk.start + 1, MAX_DOCUMENT_CHARS, "chunk end")
            expected_id = f"{chunk.document_id}:{chunk.start:06d}-{chunk.end:06d}"
            if chunk.id != expected_id or chunk.end - chunk.start != len(chunk.text):
                raise ValueError("chunk ID or offsets do not match text")
            if len(chunk.text) > self.chunk_size or chunk.id in ids:
                raise ValueError("oversized or duplicate chunk")
            ids.add(chunk.id)
        matrix = np.asarray(vectors)
        if matrix.dtype.kind not in "fiu" or matrix.shape != (len(self.chunks), self.dimension):
            raise ValueError("index vectors have incompatible shape or type")
        matrix = matrix.astype(np.float64)
        if not np.isfinite(matrix).all() or not np.allclose(
            np.linalg.norm(matrix, axis=1), 1.0, rtol=0, atol=1e-5
        ):
            raise ValueError("stored vectors must be finite and normalized")
        self.vectors = matrix.copy()
        self.vectors.setflags(write=False)

    def _search(self, query: str, k: int, document_level: bool) -> list[dict]:
        validate_query(query)
        _integer(k, 1, MAX_CHUNKS, "k")
        if self.encoder.identity != self.model_identity:
            raise ValueError("encoder identity changed since index construction")
        query_vector = normalize_vectors(self.encoder.encode([query]), self.dimension)
        if query_vector.shape != (1, self.dimension):
            raise ValueError("encoder must return one query vector")
        scores = np.clip(self.vectors @ query_vector[0], -1.0, 1.0)
        return _rank_rows(
            [
                _result(chunk, float(score))
                for chunk, score in zip(self.chunks, scores, strict=True)
            ],
            k,
            document_level,
        )

    def search(self, query: str, k: int = 3) -> list[dict]:
        _integer(k, 1, 50, "k")
        return self._search(query, k, False)

    def search_documents(self, query: str, k: int = 3) -> list[dict]:
        _integer(k, 1, MAX_DOCUMENTS, "k")
        return self._search(query, k, True)

    def save(self, path: Path) -> None:
        payload = {
            "schema_version": 1,
            "model_identity": self.model_identity,
            "dimension": self.dimension,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "vectors": self.vectors.tolist(),
        }
        data = canonical({"index": payload, "sha256": sha256(payload)}) + b"\n"
        if len(data) > MAX_INDEX_BYTES:
            raise ValueError("serialized index exceeds byte limit")
        path.write_bytes(data)


def build_index(documents: list[Document], encoder, *, chunk_size=600, overlap=80) -> VectorIndex:
    chunks = chunk_documents(documents, chunk_size, overlap)
    batches = [
        encoder.encode([chunk.text for chunk in chunks[start : start + 128]])
        for start in range(0, len(chunks), 128)
    ]
    vectors = normalize_vectors(np.concatenate(batches, axis=0), encoder.dimension)
    return VectorIndex(chunks, vectors, encoder, chunk_size=chunk_size, overlap=overlap)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def load_index(path: Path, encoder) -> VectorIndex:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_INDEX_BYTES + 1)
        if len(data) > MAX_INDEX_BYTES:
            raise ValueError("index exceeds byte limit")
        envelope = json.loads(data, object_pairs_hook=_unique_object)
        if not isinstance(envelope, dict) or set(envelope) != {"index", "sha256"}:
            raise ValueError("invalid index envelope")
        payload = envelope["index"]
        if not isinstance(payload, dict) or set(payload) != {
            "schema_version",
            "model_identity",
            "dimension",
            "chunk_size",
            "overlap",
            "chunks",
            "vectors",
        }:
            raise ValueError("invalid index schema")
        if envelope["sha256"] != sha256(payload):
            raise ValueError("index integrity mismatch")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
            raise ValueError("unsupported index version")
        if (
            payload["model_identity"] != encoder.identity
            or payload["dimension"] != encoder.dimension
        ):
            raise ValueError("incompatible encoder model identity or dimension")
        _integer(payload["dimension"], 1, 1024, "dimension")
        rows = payload["chunks"]
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_CHUNKS:
            raise ValueError("invalid chunk count")
        chunks = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "id",
                "document_id",
                "title",
                "text",
                "start",
                "end",
            }:
                raise ValueError("invalid chunk record")
            chunks.append(Chunk(**row))
        vectors = payload["vectors"]
        if not isinstance(vectors, list) or len(vectors) != len(chunks):
            raise ValueError("invalid vector rows")
        for row in vectors:
            if (
                not isinstance(row, list)
                or len(row) != encoder.dimension
                or any(type(number) not in (int, float) for number in row)
            ):
                raise ValueError("invalid vector values")
        return VectorIndex(
            chunks,
            np.asarray(vectors),
            encoder,
            chunk_size=payload["chunk_size"],
            overlap=payload["overlap"],
        )
    except (OSError, UnicodeError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise ValueError(f"invalid or unreadable index: {error}") from error
