import json
from dataclasses import replace

import numpy as np
import pytest

from localrag.retrieval import (
    MAX_INDEX_BYTES,
    Document,
    VectorIndex,
    build_index,
    chunk_documents,
    keyword_search,
    load_index,
    normalize_vectors,
    parse_documents,
    sha256,
)


class FakeEncoder:
    """Deterministic protocol fixture; this establishes no semantic-model quality."""

    dimension = 3
    identity = {"model": "deterministic-software-fixture", "dimension": 3}

    def encode(self, texts):
        return np.array([[1.0, 1.0 if "beta" in text else 0.0, 0.0] for text in texts])


@pytest.fixture
def encoder():
    return FakeEncoder()


@pytest.fixture
def index(encoder):
    return build_index(
        [
            Document("alpha", "Alpha reference", "alpha information"),
            Document("beta", "Beta reference", "beta information"),
        ],
        encoder,
    )


def test_character_chunks_preserve_exact_offsets_and_overlap():
    source = "abcdefgh" * 12
    chunks = chunk_documents([Document("source", "Source", source)], chunk_size=32, overlap=8)
    assert [(chunk.start, chunk.end) for chunk in chunks] == [(0, 32), (24, 56), (48, 80), (72, 96)]
    assert all(chunk.text == source[chunk.start : chunk.end] for chunk in chunks)
    assert chunks[0].id == "source:000000-000032"
    assert chunks == chunk_documents([Document("source", "Source", source)], 32, 8)
    assert (
        "".join(
            chunk.text if position == 0 else chunk.text[8:] for position, chunk in enumerate(chunks)
        )
        == source
    )


def test_exact_boundary_does_not_create_redundant_tail():
    assert len(chunk_documents([Document("source", "Source", "x" * 64)], 32, 0)) == 2


def test_chunk_order_is_canonical_and_skips_whitespace_windows():
    docs = [Document("zulu", "Z", "z"), Document("alpha", "A", " " * 32 + "a")]
    chunks = chunk_documents(docs, 32, 0)
    assert [chunk.document_id for chunk in chunks] == ["alpha", "zulu"]
    assert chunks[0].start == 32


@pytest.mark.parametrize(
    "chunk_size,overlap", [(31, 0), (2001, 0), (32, 32), (32, -1), (True, 0), (32, True)]
)
def test_invalid_chunk_parameters(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_documents([Document("doc", "Doc", "text")], chunk_size, overlap)


def test_empty_duplicate_and_oversized_corpora_rejected():
    doc = Document("doc", "Doc", "text")
    for docs in [[], [doc, doc], [doc] * 101, ["not a document"]]:
        with pytest.raises(ValueError):
            chunk_documents(docs)
    with pytest.raises(ValueError):
        chunk_documents([Document(f"doc-{i}", "Title", "x" * 20000) for i in range(11)])
    with pytest.raises(ValueError):
        chunk_documents([Document("doc", "Title", "x" * 20000)], 32, 31)


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"id": "UPPER", "title": "Title", "text": "text"},
        {"id": "doc", "title": "", "text": "text"},
        {"id": "doc", "title": "Title", "text": " "},
        {"id": "doc", "title": "Title", "text": "text", "extra": 1},
    ],
)
def test_document_schema(record):
    with pytest.raises(ValueError):
        parse_documents([record])


def test_normalization_is_correct_and_does_not_mutate_input():
    original = np.array([[3.0, 4.0, 0.0]])
    result = normalize_vectors(original, 3)
    np.testing.assert_allclose(result, [[0.6, 0.8, 0.0]])
    np.testing.assert_array_equal(original, [[3.0, 4.0, 0.0]])


@pytest.mark.parametrize(
    "values",
    [
        [[0.0, 0.0, 0.0]],
        [[float("nan"), 1, 2]],
        [[float("inf"), 1, 2]],
        [[1, 2]],
        [[True, False, True]],
        [["1", "2", "3"]],
        [1, 2, 3],
    ],
)
def test_invalid_encoder_vectors(values):
    with pytest.raises(ValueError):
        normalize_vectors(values, 3)


def test_score_order_source_references_and_deterministic_ties(index):
    assert index.search("beta")[0]["document_id"] == "beta"
    assert index.search("alpha")[0]["score"] == 1.0
    rows = index.search("unrelated")
    assert [row["document_id"] for row in rows] == ["alpha", "beta"]
    assert all(-1 <= row["score"] <= 1 for row in rows)
    assert rows[0]["text"] == "alpha information"
    assert rows[0]["start"] == 0


def test_keyword_baseline_counts_unique_tokens_and_omits_zero_overlap(index):
    rows = keyword_search(index.chunks, "beta beta unavailable")
    assert len(rows) == 1
    assert rows[0]["document_id"] == "beta"
    assert rows[0]["score"] == 0.5
    assert keyword_search(index.chunks, "nothing") == []
    assert keyword_search(index.chunks, "!!!") == []


def test_document_ranking_deduplicates_before_top_k(encoder):
    docs = [Document("alpha", "A", "alpha " * 20), Document("beta", "B", "beta")]
    index = build_index(docs, encoder, chunk_size=32, overlap=0)
    assert len(index.search("alpha", k=3)) == 3
    assert len(index.search_documents("alpha", k=3)) == 2
    assert len(keyword_search(index.chunks, "alpha", k=3, document_level=True)) == 1


@pytest.mark.parametrize(
    "query,k", [("", 3), (" " * 5, 3), ("x" * 8193, 3), ("x", 0), ("x", 51), ("x", True)]
)
def test_query_and_ranking_limits(index, query, k):
    with pytest.raises(ValueError):
        index.search(query, k)


def test_index_roundtrip_matches_exact_rankings(tmp_path, index, encoder):
    path = tmp_path / "index.json"
    index.save(path)
    loaded = load_index(path, encoder)
    assert loaded.search("beta") == index.search("beta")
    np.testing.assert_array_equal(loaded.vectors, index.vectors)
    assert not loaded.vectors.flags.writeable


def test_incompatible_encoder_identity_is_rejected(tmp_path, index):
    path = tmp_path / "index.json"
    index.save(path)

    class OtherEncoder(FakeEncoder):
        identity = {"model": "different-model", "dimension": 3}

    with pytest.raises(ValueError, match="identity"):
        load_index(path, OtherEncoder())


def test_integrity_rejects_changed_vector(tmp_path, index, encoder):
    path = tmp_path / "index.json"
    index.save(path)
    envelope = json.loads(path.read_text())
    envelope["index"]["vectors"][0][0] += 0.01
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="integrity"):
        load_index(path, encoder)


@pytest.mark.parametrize(
    "mutation",
    [
        "dimension",
        "float-dimension",
        "vectors",
        "norm",
        "nan",
        "boolean",
        "duplicate",
        "offset",
        "chunkkeys",
        "version",
    ],
)
def test_schema_rejects_corruption_even_with_recomputed_hash(tmp_path, index, encoder, mutation):
    path = tmp_path / "index.json"
    index.save(path)
    envelope = json.loads(path.read_text())
    payload = envelope["index"]
    if mutation == "dimension":
        payload["dimension"] = 4
    elif mutation == "float-dimension":
        payload["dimension"] = 3.0
    elif mutation == "vectors":
        payload["vectors"] = [[1.0]]
    elif mutation == "norm":
        payload["vectors"][0] = [2.0, 0.0, 0.0]
    elif mutation == "nan":
        payload["vectors"][0][0] = float("nan")
    elif mutation == "boolean":
        payload["vectors"][0][0] = True
    elif mutation == "duplicate":
        payload["chunks"][1] = payload["chunks"][0]
    elif mutation == "offset":
        payload["chunks"][0]["start"] = -1
    elif mutation == "chunkkeys":
        payload["chunks"][0]["extra"] = "x"
    elif mutation == "version":
        payload["schema_version"] = True
    if mutation != "nan":
        envelope["sha256"] = sha256(payload)
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError):
        load_index(path, encoder)


@pytest.mark.parametrize(
    "data",
    [
        b"oops",
        b"[]",
        b"{}",
        b'{"index":{},"index":{}}',
        b"x" * (MAX_INDEX_BYTES + 1),
        b"[" * 2000 + b"0" + b"]" * 2000,
    ],
)
def test_malformed_indices(tmp_path, encoder, data):
    path = tmp_path / "bad.json"
    path.write_bytes(data)
    with pytest.raises(ValueError):
        load_index(path, encoder)


def test_constructor_rejects_invalid_chunk_and_bad_stored_vectors(index, encoder):
    for chunks, vectors in [
        ([], np.empty((0, 3))),
        ([replace(index.chunks[0], id="wrong")], np.array([[1.0, 0.0, 0.0]])),
        ([index.chunks[0]], np.array([[0.0, 0.0, 0.0]])),
        (["invalid"], np.array([[1.0, 0.0, 0.0]])),
    ]:
        with pytest.raises(ValueError):
            VectorIndex(chunks, vectors, encoder)
