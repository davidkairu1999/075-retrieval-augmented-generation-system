"""Pinned local ONNX sentence embeddings, with explicit verified downloads only."""

import hashlib
import importlib.metadata
import json
import os
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSION = 384
MAX_TOKENS = 256
MAX_TEXTS = 512
MAX_TEXT_CHARS = 8192
BATCH_SIZE = 8
FILES = {
    "model.onnx": {
        "remote": "onnx/model.onnx",
        "size": 90405214,
        "sha256": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    },
    "tokenizer.json": {
        "remote": "tokenizer.json",
        "size": 466247,
        "sha256": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    },
}


class EncoderError(ValueError):
    """Model integrity, runtime contract, or bounded input validation failed."""


def model_directory(model_dir: Path | None = None) -> Path:
    selected = model_dir if model_dir is not None else os.environ.get("PROJECT100_MODEL_DIR")
    return Path(selected) if selected is not None else Path.cwd() / ".cache" / "model"


def _safe_path(path: Path) -> Path:
    # Do not resolve away a symlink before rejecting it, including symlink ancestors.
    absolute = Path(os.path.abspath(path))
    for candidate in [*reversed(absolute.parents), absolute]:
        if candidate.is_symlink():
            raise EncoderError("model paths must not contain symbolic links")
    return absolute


def _verify_file(path: Path, expected: dict) -> None:
    path = _safe_path(path)
    if not path.is_file():
        raise EncoderError(f"missing model artifact: {path.name}; run explicit download setup")
    if path.stat().st_size != expected["size"]:
        raise EncoderError(f"artifact size mismatch: {path.name}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected["sha256"]:
        raise EncoderError(f"artifact integrity mismatch: {path.name}")


def identity() -> dict:
    return {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "weight_sha256": FILES["model.onnx"]["sha256"],
        "tokenizer_sha256": FILES["tokenizer.json"]["sha256"],
        "dimension": DIMENSION,
        "pooling": "attention-mask mean then L2 normalization",
        "max_tokens": MAX_TOKENS,
        "quantization": "none; FP32 ONNX",
    }


def runtime_details() -> dict:
    return {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "onnxruntime", "tokenizers")
        },
        "provider": "CPUExecutionProvider",
        "intra_op_threads": 1,
        "inter_op_threads": 1,
    }


class _TrustedRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        hostname = target.hostname or ""
        trusted = hostname == "huggingface.co" or hostname.endswith((".huggingface.co", ".hf.co"))
        if (
            target.scheme != "https"
            or not trusted
            or target.username is not None
            or target.password is not None
            or target.port not in (None, 443)
        ):
            raise EncoderError("model download redirected outside trusted HTTPS artifact hosts")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def ensure_model(model_dir: Path) -> dict:
    """Explicitly provision only the two pinned artifacts; existing corrupt files fail closed."""
    directory = _safe_path(model_directory(model_dir))
    directory.mkdir(parents=True, exist_ok=True)
    opener = build_opener(ProxyHandler({}), _TrustedRedirects())
    for filename, expected in FILES.items():
        destination = _safe_path(directory / filename)
        if destination.exists():
            _verify_file(destination, expected)
            continue
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{expected['remote']}"
        partial = None
        try:
            deadline = time.monotonic() + 180
            with opener.open(url, timeout=20) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) != expected["size"]:
                    raise EncoderError("download size does not match pinned artifact")
                with tempfile.NamedTemporaryFile(
                    dir=directory, prefix=f".{filename}.", suffix=".part", delete=False
                ) as handle:
                    partial = Path(handle.name)
                    size = 0
                    while True:
                        if time.monotonic() > deadline:
                            raise EncoderError("model download exceeded 180-second deadline")
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        size += len(block)
                        if size > expected["size"]:
                            raise EncoderError("download exceeds pinned artifact size")
                        handle.write(block)
                    handle.flush()
                    os.fsync(handle.fileno())
            _verify_file(partial, expected)
            _safe_path(destination)
            os.replace(partial, destination)
            partial = None
        except (OSError, ValueError) as error:
            if isinstance(error, EncoderError):
                raise
            raise EncoderError(f"model download failed: {filename}") from error
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
    return identity()


def masked_mean_normalize(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pool attended token vectors, then return finite unit sentence vectors."""
    if not isinstance(hidden, np.ndarray) or not isinstance(mask, np.ndarray):
        raise EncoderError("pooling requires numeric arrays")
    if hidden.ndim != 3 or mask.ndim != 2 or hidden.shape[:2] != mask.shape:
        raise EncoderError("token embeddings and attention masks have incompatible shapes")
    if hidden.shape[2] == 0 or hidden.dtype.kind not in "fiu" or mask.dtype.kind not in "fibu":
        raise EncoderError("pooling requires numeric nonempty embedding dimensions")
    if not np.isfinite(hidden).all() or not np.isin(mask, [0, 1]).all():
        raise EncoderError("nonfinite token embeddings or nonbinary attention mask")
    counts = mask.sum(axis=1, dtype=np.float64)
    if np.any(counts <= 0):
        raise EncoderError("each sentence must contain attended tokens")
    means = (hidden * mask[:, :, None]).sum(axis=1, dtype=np.float64) / counts[:, None]
    maximum = np.max(np.abs(means), axis=1)
    if np.any(maximum <= 0) or not np.isfinite(maximum).all():
        raise EncoderError("model produced invalid or zero sentence vectors")
    scaled = means / maximum[:, None]
    vectors = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    return vectors.astype(np.float32)


class Encoder:
    dimension = DIMENSION

    def __init__(self, model_dir: Path | None = None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        directory = _safe_path(model_directory(model_dir))
        for filename, expected in FILES.items():
            _verify_file(directory / filename, expected)
        self._identity = identity()
        self._runtime = runtime_details()
        try:
            self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            self._tokenizer.enable_truncation(max_length=MAX_TOKENS)
            self._tokenizer.no_padding()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.enable_cpu_mem_arena = False
            self._session = ort.InferenceSession(
                str(directory / "model.onnx"),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as error:
            raise EncoderError(
                "verified model could not initialize in local CPU runtime"
            ) from error
        inputs = self._session.get_inputs()
        if {node.name for node in inputs} != {"input_ids", "attention_mask", "token_type_ids"}:
            raise EncoderError("unexpected ONNX input names")
        if any(node.type != "tensor(int64)" or len(node.shape) != 2 for node in inputs):
            raise EncoderError("unexpected ONNX input types or dimensions")
        outputs = self._session.get_outputs()
        if (
            not outputs
            or len(outputs[0].shape) != 3
            or outputs[0].shape[-1] != DIMENSION
            or outputs[0].type != "tensor(float)"
        ):
            raise EncoderError("unexpected ONNX output dimension or type")
        self._output_name = outputs[0].name

    @property
    def identity(self) -> dict:
        # Callers cannot mutate the identity used for index compatibility checks.
        return json.loads(json.dumps(self._identity))

    @property
    def runtime(self) -> dict:
        return json.loads(json.dumps(self._runtime))

    def encode(self, texts: list[str]) -> np.ndarray:
        if not isinstance(texts, list) or len(texts) > MAX_TEXTS:
            raise EncoderError("encode expects a list of at most 512 texts")
        if any(
            not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS
            for text in texts
        ):
            raise EncoderError("each text must be nonblank and at most 8192 characters")
        if not texts:
            return np.empty((0, DIMENSION), dtype=np.float32)
        batches = []
        for start in range(0, len(texts), BATCH_SIZE):
            encoded = [self._tokenizer.encode(text) for text in texts[start : start + BATCH_SIZE]]
            width = max(len(sentence.ids) for sentence in encoded)
            inputs = {
                "input_ids": np.zeros((len(encoded), width), dtype=np.int64),
                "attention_mask": np.zeros((len(encoded), width), dtype=np.int64),
                "token_type_ids": np.zeros((len(encoded), width), dtype=np.int64),
            }
            for index, sentence in enumerate(encoded):
                size = len(sentence.ids)
                inputs["input_ids"][index, :size] = sentence.ids
                inputs["attention_mask"][index, :size] = sentence.attention_mask
                inputs["token_type_ids"][index, :size] = sentence.type_ids
            try:
                hidden = self._session.run([self._output_name], inputs)[0]
            except Exception as error:
                raise EncoderError("local encoder inference failed") from error
            if hidden.shape != (len(encoded), width, DIMENSION):
                raise EncoderError("model returned an incompatible token embedding shape")
            batches.append(masked_mean_normalize(hidden, inputs["attention_mask"]))
        return np.concatenate(batches, axis=0)
