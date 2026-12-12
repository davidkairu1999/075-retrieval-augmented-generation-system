import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request

import numpy as np
import pytest

import localrag.encoder as module
from localrag.encoder import (
    DIMENSION,
    FILES,
    MAX_TEXT_CHARS,
    MAX_TEXTS,
    MAX_TOKENS,
    Encoder,
    EncoderError,
    _TrustedRedirects,
    _verify_file,
    ensure_model,
    masked_mean_normalize,
    model_directory,
)


@pytest.fixture(scope="module")
def actual_encoder():
    # This fixture deliberately requires the real pinned files. Missing weights fail tests.
    return Encoder()


def test_masked_mean_and_l2_normalization_match_hand_calculation():
    hidden = np.array([[[2.0, 0.0], [0.0, 4.0], [999.0, 999.0]]])
    mask = np.array([[1, 1, 0]])
    actual = masked_mean_normalize(hidden, mask)
    np.testing.assert_allclose(actual, [[1 / np.sqrt(5), 2 / np.sqrt(5)]], atol=1e-7)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-7)


@pytest.mark.parametrize(
    "hidden,mask",
    [
        ([], np.ones((1, 1))),
        (np.ones((1, 1, 2)), []),
        (np.ones((1, 2)), np.ones((1, 1))),
        (np.ones((1, 2, 3)), np.ones((1, 1))),
        (np.ones((1, 1, 0)), np.ones((1, 1))),
        (np.array([[["x"]]]), np.ones((1, 1))),
        (np.ones((1, 1, 2)), np.array([["x"]])),
        (np.ones((1, 1, 2)), np.array([[2]])),
        (np.ones((1, 1, 2)), np.array([[float("nan")]])),
        (np.ones((1, 1, 2)), np.zeros((1, 1))),
        (np.zeros((1, 1, 2)), np.ones((1, 1))),
        (np.full((1, 1, 2), float("inf")), np.ones((1, 1))),
    ],
)
def test_pooling_rejects_invalid_shapes_masks_and_vectors(hidden, mask):
    with pytest.raises(EncoderError):
        masked_mean_normalize(hidden, mask)


def test_actual_encoder_runs_real_pinned_weights_and_normalizes(actual_encoder):
    texts = ["A database stores records.", "The archive keeps structured information."]
    vectors = actual_encoder.encode(texts)
    assert vectors.shape == (2, DIMENSION)
    assert vectors.dtype == np.float32
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)
    assert not np.allclose(vectors[0], vectors[1])
    assert actual_encoder.runtime["provider"] == "CPUExecutionProvider"
    assert actual_encoder.runtime["intra_op_threads"] == 1


def test_actual_encoder_batch_padding_does_not_change_sentence_embedding(actual_encoder):
    short = "A local backup protects files."
    long = "A structured database transaction groups updates and either commits or rolls back."
    together = actual_encoder.encode([short, long])
    alone = actual_encoder.encode([short])
    np.testing.assert_allclose(together[0], alone[0], atol=2e-6, rtol=0)
    # More than one internal batch exercises concatenation without a model replacement.
    repeated = actual_encoder.encode([short] * 9)
    assert repeated.shape == (9, DIMENSION)
    np.testing.assert_allclose(repeated, np.repeat(alone, 9, axis=0), atol=2e-6, rtol=0)


def test_actual_token_truncation_and_empty_input(actual_encoder):
    encoded = actual_encoder._tokenizer.encode("database " * 500)
    assert len(encoded.ids) == MAX_TOKENS
    empty = actual_encoder.encode([])
    assert empty.shape == (0, DIMENSION)
    assert empty.dtype == np.float32


@pytest.mark.parametrize(
    "texts",
    ["a text", ("a text",), None, [None], [""], ["  "], ["x" * (MAX_TEXT_CHARS + 1)]],
)
def test_encoder_rejects_invalid_inputs(actual_encoder, texts):
    with pytest.raises(EncoderError):
        actual_encoder.encode(texts)


def test_encoder_rejects_overlarge_text_count_before_inference(actual_encoder):
    with pytest.raises(EncoderError):
        actual_encoder.encode(["x"] * (MAX_TEXTS + 1))


def test_model_identity_is_defensive_and_matches_packaged_manifest(actual_encoder):
    manifest = json.loads(Path(module.__file__).with_name("embedding-provenance.json").read_text())
    identity = actual_encoder.identity
    assert identity["model_id"] == manifest["model_id"]
    assert identity["revision"] == manifest["revision"]
    assert identity["dimension"] == DIMENSION
    assert identity["weight_sha256"] == FILES["model.onnx"]["sha256"]
    assert identity["tokenizer_sha256"] == FILES["tokenizer.json"]["sha256"]
    assert "runtime" not in identity
    identity["dimension"] = 1
    assert actual_encoder.identity["dimension"] == DIMENSION
    runtime = actual_encoder.runtime
    runtime["versions"]["numpy"] = "modified"
    assert actual_encoder.runtime["versions"]["numpy"] != "modified"


def test_default_cache_path_and_explicit_override(tmp_path, monkeypatch):
    monkeypatch.delenv("PROJECT100_MODEL_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert model_directory() == tmp_path / ".cache" / "model"
    monkeypatch.setenv("PROJECT100_MODEL_DIR", str(tmp_path / "configured"))
    assert model_directory() == tmp_path / "configured"
    assert model_directory(tmp_path / "explicit") == tmp_path / "explicit"


def test_missing_and_size_mismatched_artifacts_fail_before_runtime(tmp_path):
    with pytest.raises(EncoderError, match="missing model artifact"):
        Encoder(tmp_path)
    (tmp_path / "model.onnx").write_bytes(b"not a model")
    with pytest.raises(EncoderError, match="size mismatch"):
        Encoder(tmp_path)


def test_same_size_hash_mismatch_and_symlinks_fail_closed(tmp_path):
    path = tmp_path / "artifact"
    path.write_bytes(b"bad")
    expected = {"size": 3, "sha256": hashlib.sha256(b"yes").hexdigest()}
    with pytest.raises(EncoderError, match="integrity"):
        _verify_file(path, expected)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(EncoderError, match="symbolic links"):
        _verify_file(link, expected)
    directory_link = tmp_path / "linked-directory"
    directory_link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(EncoderError, match="symbolic links"):
        ensure_model(directory_link / "new-cache")
    assert not (tmp_path / "new-cache").exists()


class Response(io.BytesIO):
    def __init__(self, content, headers=None):
        super().__init__(content)
        self.headers = {} if headers is None else headers


@pytest.fixture
def download_protocol(monkeypatch):
    # Tiny bytes isolate download failure paths; never substitute for encoder inference.
    content = {"model.onnx": b"example weights", "tokenizer.json": b"example tokenizer"}
    records = {
        name: {"remote": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in content.items()
    }
    monkeypatch.setattr(module, "FILES", records)
    calls = []

    class Opener:
        def open(self, url, timeout):
            calls.append((url, timeout))
            return Response(content[url.rsplit("/", 1)[-1]])

    monkeypatch.setattr(module, "build_opener", lambda *args: Opener())
    return content, calls


def test_explicit_download_checks_hash_and_reuses_only_valid_files(tmp_path, download_protocol):
    content, calls = download_protocol
    ensure_model(tmp_path)
    assert len(calls) == 2
    assert all(f"/resolve/{module.REVISION}/" in url for url, _ in calls)
    assert all((tmp_path / name).read_bytes() == data for name, data in content.items())
    ensure_model(tmp_path)
    assert len(calls) == 2
    (tmp_path / "model.onnx").write_bytes(b"corrupt")
    with pytest.raises(EncoderError):
        ensure_model(tmp_path)
    assert len(calls) == 2


@pytest.mark.parametrize("content", [b"too short", b"x" * 15, b"x" * 16])
def test_failed_download_never_publishes_partial_artifacts(
    tmp_path, download_protocol, monkeypatch, content
):
    class Opener:
        def open(self, url, timeout):
            return Response(content)

    monkeypatch.setattr(module, "build_opener", lambda *args: Opener())
    with pytest.raises(EncoderError):
        ensure_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_deadline_cleans_partial_file(tmp_path, download_protocol, monkeypatch):
    clock = iter([0, 181])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))
    with pytest.raises(EncoderError, match="deadline"):
        ensure_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "target",
    [
        "http://huggingface.co/model",
        "https://example.com/model",
        "https://user@huggingface.co/model",
    ],
)
def test_download_refuses_untrusted_redirects(target):
    with pytest.raises(EncoderError, match="trusted HTTPS"):
        _TrustedRedirects().redirect_request(
            Request("https://huggingface.co/model"), None, 302, "Found", {}, target
        )
