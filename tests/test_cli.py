import json

import numpy as np
import pytest

from localrag.__main__ import main


class ProtocolEncoder:
    dimension = 3
    identity = {"dimension": 3, "model": "software-fixture"}

    def __init__(self, model_dir=None):
        pass

    def encode(self, texts):
        return np.array([[1.0, 0.0, 0.0] for text in texts])


class ProtocolLLM:
    last_receipt = {"kind": "software-fixture"}

    def generate(self, prompt, schema):
        return {"answer": "", "citations": [], "abstain": True}


def test_cli_ingest_ask_and_validation(tmp_path, monkeypatch, capsys):
    from localrag import __main__ as cli
    from localrag import llm

    monkeypatch.setattr(cli, "Encoder", ProtocolEncoder)
    monkeypatch.setattr(llm, "LLMClient", ProtocolLLM)
    path = tmp_path / "index.json"
    assert main(["ingest", "--output", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["dimension"] == 3
    assert main(["ask", "--index", str(path), "--question", "Question?"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "abstained"
    assert main(["ask", "--index", str(path), "--question", "Question?", "--top-k", "0"]) == 2
    assert "top_k" in capsys.readouterr().err
    corpus = tmp_path / "custom.json"
    corpus.write_text(
        json.dumps([{"id": "example", "title": "Synthetic", "text": "A fictional fact."}])
    )
    assert main(["ingest", "--output", str(path), "--corpus", str(corpus)]) == 0
    assert json.loads(capsys.readouterr().out)["chunks"] == 1


def test_cli_evaluation_dispatch_preserves_exact_report(tmp_path, monkeypatch, capsys):
    from localrag import __main__ as cli

    report = {"kind": "CLI serialization fixture"}
    monkeypatch.setattr(cli, "evaluate", lambda split, model_dir: report)
    path = tmp_path / "report.json"
    assert main(["evaluate", "--split", "development", "--output", str(path)]) == 0
    assert json.loads(path.read_text()) == report
    assert json.loads(capsys.readouterr().out) == report


def test_cli_help():
    with pytest.raises(SystemExit) as error:
        main(["--help"])
    assert error.value.code == 0


def test_demo_preserves_every_failed_model_outcome_before_failing(tmp_path, monkeypatch):
    from localrag import demo

    report = {
        "records": [
            {
                "actual": {
                    "generation_attempted": True,
                    "status": "rejected",
                    "model_receipt": {"raw_output": "invalid synthetic reply"},
                }
            }
        ]
    }
    monkeypatch.setattr(demo, "evaluate", lambda model_dir: report)
    monkeypatch.setenv("PROJECT100_EVIDENCE_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="no valid actual model response"):
        demo.run_demo()
    saved = json.loads((tmp_path / "model-evaluation.json").read_text())
    assert saved == report
