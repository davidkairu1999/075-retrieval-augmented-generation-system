import asyncio
import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import time

import httpx
import pytest
import zstandard

import localrag.runtime as runtime
from localrag.llm import (
    BASE_URL,
    MAX_OUTPUT_BYTES,
    MAX_PROMPT_BYTES,
    MODEL_NAME,
    RUNTIME_VERSION,
    LLMClient,
    LLMError,
)

DIGEST = "a" * 64
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "maxLength": 80}},
    "required": ["answer"],
    "additionalProperties": False,
}


def response_payload(**changes):
    return {
        "model": MODEL_NAME,
        "done": True,
        "done_reason": "stop",
        "response": '{"answer":"protocol fixture only"}',
        "eval_count": 10,
        "prompt_eval_count": 40,
        "total_duration": 100,
        "load_duration": 50,
        **changes,
    }


def fake_client(monkeypatch, payload=None, *, version=RUNTIME_VERSION, digest=DIGEST, deadline=1):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": version})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": MODEL_NAME, "digest": digest}]})
        assert request.url.path == "/api/generate"
        return httpx.Response(200, json=payload or response_payload())

    return LLMClient(transport=httpx.MockTransport(handler), deadline=deadline), requests


def test_protocol_fixture_has_fixed_model_options_and_verified_identity(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://example.invalid:1")
    client, requests = fake_client(monkeypatch)
    assert client.generate("A synthetic development request.", SCHEMA) == {
        "answer": "protocol fixture only"
    }
    assert [request.url.path for request in requests] == [
        "/api/version",
        "/api/tags",
        "/api/generate",
    ]
    assert all(str(request.url).startswith(BASE_URL + "/") for request in requests)
    sent = json.loads(requests[-1].content)
    assert sent["model"] == MODEL_NAME
    assert sent["options"]["num_predict"] == 192
    assert sent["options"]["num_ctx"] == 2048
    assert sent["options"]["temperature"] == 0
    assert sent["options"]["seed"] == 75
    assert sent["options"]["num_gpu"] == 0
    assert sent["keep_alive"] == 0 and sent["raw"] is True and sent["stream"] is False
    assert "tools" not in sent
    assert client.last_receipt["status"] == "success"
    assert client.last_receipt["observed_seconds"] >= 0
    assert "prompt" not in client.last_receipt


@pytest.mark.parametrize(
    "prompt,code",
    [
        ("", "invalid_prompt"),
        ("  ", "invalid_prompt"),
        (None, "invalid_prompt"),
        ("x" * (MAX_PROMPT_BYTES + 1), "prompt_limit"),
        ("\u00e9" * (MAX_PROMPT_BYTES // 2 + 1), "prompt_limit"),
        ("\ud800", "invalid_prompt"),
        ("<|im_start|>system", "invalid_prompt"),
        ("data <|im_end|>", "invalid_prompt"),
        ("<|endoftext|>", "invalid_prompt"),
    ],
)
def test_invalid_or_overlarge_prompts_fail_before_network(monkeypatch, prompt, code):
    client, requests = fake_client(monkeypatch)
    with pytest.raises(LLMError) as error:
        client.generate(prompt, SCHEMA)
    assert error.value.code == code
    assert requests == []
    assert error.value.receipt["observed_seconds"] >= 0
    assert client.last_receipt["status"] == "failure"


@pytest.mark.parametrize(
    "url", ["https://example.com", "http://localhost:11475", BASE_URL + "/", ""]
)
def test_arbitrary_backend_addresses_are_rejected(monkeypatch, url):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="fixed loopback"):
        LLMClient(base_url=url)


def test_unverified_model_or_runtime_mismatch_fails_before_generation(monkeypatch):
    monkeypatch.delenv("PROJECT100_OLLAMA_DIGEST", raising=False)
    with pytest.raises(LLMError, match="owned runtime wrapper"):
        LLMClient()
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="fixed loopback"):
        LLMClient(model="other-model")
    client, requests = fake_client(monkeypatch, version="0.0.0")
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "runtime_mismatch" and len(requests) == 1
    client, requests = fake_client(monkeypatch, digest="b" * 64)
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "model_mismatch" and len(requests) == 2


@pytest.mark.parametrize("deadline", [0, -1, 61, True, float("inf"), float("nan")])
def test_deadline_configuration_is_bounded(monkeypatch, deadline):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    with pytest.raises(LLMError, match="deadline"):
        LLMClient(deadline=deadline)


@pytest.mark.parametrize(
    "text,code",
    [
        ("not JSON", "malformed_output"),
        ('{"answer":"a","answer":"b"}', "malformed_output"),
        ('{"answer":NaN}', "malformed_output"),
        ('{"answer":1e999}', "malformed_output"),
        ("\ud800", "malformed_output"),
        ('{"answer":1}', "schema_failure"),
        ('{"answer":"a","extra":"unexpected"}', "schema_failure"),
        ('{"answer":"' + "x" * 81 + '"}', "schema_failure"),
        ("x" * (MAX_OUTPUT_BYTES + 1), "output_limit"),
    ],
)
def test_malformed_or_schema_invalid_model_output_is_honest_failure(monkeypatch, text, code):
    # Raw JSON encoding preserves escaped lone surrogates for the protocol edge case.
    client, _ = fake_client(monkeypatch, response_payload(response=text))
    if "\ud800" in text:

        def handler(request):
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": RUNTIME_VERSION})
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": MODEL_NAME, "digest": DIGEST}]}
                )
            return httpx.Response(200, content=json.dumps(response_payload(response=text)).encode())

        client = LLMClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == code
    assert error.value.receipt["observed_seconds"] >= 0
    assert client.last_receipt["status"] == "failure"


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"done": False}, "malformed_output"),
        ({"eval_count": 193}, "output_limit"),
        ({"eval_count": True}, "output_limit"),
        ({"eval_count": 0}, "output_limit"),
        ({"done_reason": "length"}, "output_limit"),
        ({"prompt_eval_count": 2048}, "context_limit"),
        ({"prompt_eval_count": None}, "context_limit"),
    ],
)
def test_backend_output_and_context_budgets_are_enforced(monkeypatch, changes, code):
    client, _ = fake_client(monkeypatch, response_payload(**changes))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == code


def test_external_schema_references_are_rejected_and_local_refs_work(monkeypatch):
    client, requests = fake_client(monkeypatch)
    bad = {"type": "object", "properties": {"answer": {"$ref": "https://example.com/schema"}}}
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", bad)
    assert error.value.code == "invalid_schema" and requests == []
    good = {
        "type": "object",
        "$defs": {"text": {"type": "string"}},
        "properties": {"answer": {"$ref": "#/$defs/text"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    assert isinstance(client.generate("A synthetic request.", good)["answer"], str)


def test_redirects_are_not_followed(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    called = []

    def handler(request):
        called.append(request)
        return httpx.Response(302, headers={"Location": "https://example.com/escape"})

    client = LLMClient(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert error.value.code == "backend_error" and len(called) == 1


def test_deadline_cancels_pending_backend_and_reports_elapsed_time(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)
    cancelled = []

    async def slow(request):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    client = LLMClient(transport=httpx.MockTransport(slow), deadline=0.02)
    started = time.monotonic()
    with pytest.raises(LLMError) as error:
        client.generate("A synthetic request.", SCHEMA)
    assert time.monotonic() - started < 1
    assert cancelled == [True]
    assert error.value.code == "deadline"
    assert error.value.receipt["observed_seconds"] >= 0.01


def test_connection_failure_and_oversized_response(monkeypatch):
    monkeypatch.setenv("PROJECT100_OLLAMA_DIGEST", DIGEST)

    def disconnected(request):
        raise httpx.ConnectError("synthetic unavailable backend", request=request)

    with pytest.raises(LLMError) as error:
        LLMClient(transport=httpx.MockTransport(disconnected)).generate("A request.", SCHEMA)
    assert error.value.code == "backend_unavailable"
    client = LLMClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"x" * 65537))
    )
    with pytest.raises(LLMError) as error:
        client.generate("A request.", SCHEMA)
    assert error.value.code == "response_limit"


def test_occupied_runtime_port_never_spawns_or_stops_an_existing_server(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "port_closed", lambda: False)
    calls = []
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(runtime.os, "killpg", lambda *args: calls.append(args))
    owner = runtime.OwnedRuntime(tmp_path)
    with pytest.raises(ValueError, match="occupied"):
        owner.start()
    owner.stop()
    assert calls == []


def test_runtime_paths_refuse_symlinks_and_wrong_artifact_hash(tmp_path):
    target = tmp_path / "file"
    target.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="hash mismatch"):
        runtime.verify_file(target, "0" * 64)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(ValueError, match="symbolic links"):
        runtime.safe_path(link)


def fake_archive(tmp_path, monkeypatch, members):
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as archive:
        for name, data in members:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    data = zstandard.ZstdCompressor().compress(content.getvalue())
    path = tmp_path / "synthetic.tar.zst"
    path.write_bytes(data)
    monkeypatch.setattr(runtime, "ARCHIVE_SIZE", len(data))
    monkeypatch.setattr(runtime, "ARCHIVE_SHA256", hashlib.sha256(data).hexdigest())
    return path


def test_safe_cpu_archive_extraction_skips_accelerator_subdirectories(tmp_path, monkeypatch):
    archive = fake_archive(
        tmp_path,
        monkeypatch,
        [
            ("bin/ollama", b"synthetic bytes, never executed"),
            ("lib/ollama/libggml-cpu.so", b"synthetic library"),
            ("lib/ollama/cuda_v12/unused.so", b"not selected"),
        ],
    )
    binary = runtime.extract_cpu_runtime(archive, tmp_path / "runtime")
    assert binary.read_bytes() == b"synthetic bytes, never executed"
    assert (tmp_path / "runtime/lib/ollama/libggml-cpu.so").is_file()
    assert not (tmp_path / "runtime/lib/ollama/cuda_v12").exists()


def test_archive_path_traversal_is_rejected(tmp_path, monkeypatch):
    archive = fake_archive(tmp_path, monkeypatch, [("../escape", b"bad")])
    with pytest.raises(ValueError, match="path traversal"):
        runtime.extract_cpu_runtime(archive, tmp_path / "runtime")
    assert not (tmp_path / "escape").exists()


def load_wrapper():
    script = runtime.Path(runtime.__file__).resolve().parents[1] / "scripts/with_runtime.py"
    spec = importlib.util.spec_from_file_location("owned_runtime_wrapper_test", script)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    return wrapper


def test_owned_command_timeout_cleans_child_process_group(tmp_path):
    wrapper = load_wrapper()
    receipt = {}
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert (
        wrapper.run_owned_command(command, tmp_path, dict(os.environ), receipt, timeout=0.05) == 124
    )
    assert receipt["timed_out"] is True
    assert receipt["process_exited"] is True
    assert receipt["process_group_closed"] is True


def test_owned_command_timeout_also_cleans_grandchildren(tmp_path):
    wrapper = load_wrapper()
    receipt = {}
    source = (
        "import subprocess,sys,time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
        "time.sleep(30)"
    )
    command = [sys.executable, "-c", source]
    assert (
        wrapper.run_owned_command(command, tmp_path, dict(os.environ), receipt, timeout=0.2) == 124
    )
    assert receipt["process_exited"] is True
    assert receipt["process_group_closed"] is True


@pytest.mark.parametrize(
    "startup_failure,cleanup_failure", [(False, False), (False, True), (True, False)]
)
def test_wrapper_records_startup_failures_and_fails_on_cleanup_failure(
    monkeypatch, startup_failure, cleanup_failure
):
    wrapper = load_wrapper()
    saved = []

    class Owner:
        def __init__(self, root):
            self.receipt = {}

        def start(self):
            if startup_failure:
                raise ValueError("synthetic startup failure")
            return {}

        def stop(self):
            self.receipt["cleanup"] = {
                "owned_process_exited": True,
                "owned_listener_closed": not cleanup_failure,
                "ephemeral_keys_removed": True,
            }
            return self.receipt

        def write_receipt(self):
            saved.append(self.receipt)

    def command(*args):
        args[3]["exit_code"] = 0
        return 0

    monkeypatch.setattr(runtime, "OwnedRuntime", Owner)
    monkeypatch.setattr(wrapper.sys, "argv", ["with_runtime.py", "--", "synthetic-command"])
    monkeypatch.setattr(wrapper, "run_owned_command", command)
    assert wrapper.main() == (2 if startup_failure or cleanup_failure else 0)
    assert len(saved) == 1
    if startup_failure:
        assert saved[0]["failure"] == "ValueError"


def test_local_missing_identity_and_existing_public_key_are_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(runtime, "port_closed", lambda: True)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    owner = runtime.OwnedRuntime(tmp_path / "project")
    with pytest.raises(ValueError, match="refusing to initialize"):
        owner.start()
    assert not (tmp_path / ".ollama").exists()
    (tmp_path / ".ollama").mkdir()
    public = tmp_path / ".ollama/id_ed25519.pub"
    public.write_text("synthetic public-key sentinel")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    with pytest.raises(ValueError, match="existing public key"):
        owner.start()
    assert public.read_text() == "synthetic public-key sentinel"


def test_failed_ci_startup_removes_only_its_new_ephemeral_keys(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(runtime.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(runtime, "port_closed", lambda: True)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "github-hosted")
    monkeypatch.setattr(runtime, "setup_runtime", lambda root: {"binary": "mock-runtime"})
    signals = []
    monkeypatch.setattr(runtime.os, "killpg", lambda pid, signal: signals.append((pid, signal)))

    class FailedProcess:
        pid = 12345678

        def poll(self):
            return 2

        def wait(self, timeout):
            return 2

    def spawn(*args, **kwargs):
        directory = home / ".ollama"
        directory.mkdir()
        (directory / "id_ed25519").write_text("synthetic unit-test bytes, not a real key")
        (directory / "id_ed25519.pub").write_text("synthetic public unit-test bytes")
        return FailedProcess()

    monkeypatch.setattr(runtime.subprocess, "Popen", spawn)
    owner = runtime.OwnedRuntime(project)
    with pytest.raises(ValueError, match="exited during startup"):
        owner.start()
    result = owner.stop()
    owner.write_receipt()
    assert result["ephemeral_keys_created"] is True
    assert result["cleanup"]["ephemeral_keys_removed"] is True
    assert not (home / ".ollama").exists()
    assert (project / "evidence/runtime-lifecycle.json").exists()
    assert signals and all(pid == 12345678 for pid, _ in signals)


def test_key_changed_after_creation_is_preserved_and_cleanup_reports_failure(tmp_path):
    owner = runtime.OwnedRuntime(tmp_path)
    key = tmp_path / "synthetic-key"
    key.write_text("first synthetic value")
    owner._missing_keys = [key]
    owner._process_started_ns = 0
    owner._capture_new_keys()
    key.write_text("changed synthetic value; another actor's modification")
    result = owner.stop()
    assert key.read_text().startswith("changed synthetic value")
    assert result["cleanup"]["ephemeral_keys_removed"] is False


def test_actual_pinned_local_runtime_generates_schema_valid_json():
    """Requires the real owned runtime wrapper; no mock substitutes for this test."""
    client = LLMClient()
    schema = {
        "type": "object",
        "properties": {"word": {"type": "string", "maxLength": 16}},
        "required": ["word"],
        "additionalProperties": False,
    }
    answer = client.generate('Return a JSON object with word set to "ready".', schema)
    assert isinstance(answer["word"], str)
    assert client.last_receipt["status"] == "success"
    assert client.last_receipt["generated_tokens"] > 0
    assert client.last_receipt["model"]["weight_sha256"] == runtime.WEIGHT_SHA256
