"""Real end-to-end RAG; persist full observations and display a concise actual transcript."""

import json
import os
import tempfile
from pathlib import Path

from .encoder import Encoder
from .evaluation import evaluate, load_benchmark
from .retrieval import build_index, load_index


def run_demo(model_dir: Path | None = None) -> dict:
    report = evaluate(model_dir=model_dir)
    evidence_dir = os.environ.get("PROJECT100_EVIDENCE_DIR")
    if evidence_dir:
        directory = Path(evidence_dir)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("explicit evidence directory must be an existing nonsymlink directory")
        (directory / "model-evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    if not any(
        record["actual"]["generation_attempted"]
        and record["actual"]["status"] in {"answered", "abstained"}
        for record in report["records"]
    ):
        raise RuntimeError("no valid actual model response; inspect retained runtime evidence")
    documents, _, _ = load_benchmark()
    encoder = Encoder(model_dir)
    index = build_index(documents, encoder)
    with tempfile.TemporaryDirectory(prefix="localrag-index-", dir=Path.cwd()) as temporary:
        path = Path(temporary) / "index.json"
        index.save(path)
        restored = load_index(path, encoder)
        question = report["records"][0]["gold"]["question"]
        assert restored.search(question) == index.search(question)
    selected = report["records"][:2]
    for record in report["records"]:
        if record not in selected and (
            not record["grade"]["correct"] or record["expected_behavior"] == "abstain"
        ):
            selected.append(record)
        if len(selected) == 4:
            break
    examples = [
        {
            "id": record["id"],
            "question": record["gold"]["question"],
            "expected_behavior": record["expected_behavior"],
            "correct": record["grade"]["correct"],
            "status": record["actual"]["status"],
            "answer": record["actual"]["answer"],
            "reason": record["actual"]["reason"],
            "citations": record["actual"]["citations"],
            "context": record["actual"]["context"],
        }
        for record in selected
    ]
    return {
        "kind": "actual pinned embeddings and local Qwen generation; no tools",
        "provenance": report["provenance"],
        "embedding_model": report["embedding_model"],
        "language_model": report["language_model"],
        "configuration": report["configuration"],
        "metrics": report["metrics"],
        "examples": examples,
        "full_evaluation_saved": bool(evidence_dir),
        "cleanup": {
            "temporary_index_removed": not Path(temporary).exists(),
            "persisted_index_retrieval_identical": True,
            "runtime_lifecycle": "explicit wrapper owns runtime and records shutdown",
        },
    }
