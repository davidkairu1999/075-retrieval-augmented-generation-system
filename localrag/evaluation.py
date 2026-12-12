"""Frozen objective fact/abstention checks; no model grades its own answer."""

import hashlib
import json
import re
from importlib import resources
from pathlib import Path

from .encoder import Encoder
from .pipeline import (
    DEFAULT_TOP_K,
    INSTRUCTIONS,
    MAX_CONTEXT_BYTES,
    MAX_PROMPT_BYTES,
    MAX_QUESTION_BYTES,
    MIN_RETRIEVAL_SCORE,
    RAG,
)
from .retrieval import build_index, parse_documents


def load_benchmark() -> tuple[list, dict, dict]:
    source = resources.files("localrag").joinpath("data")
    corpus = source.joinpath("corpus.json").read_bytes()
    cases = source.joinpath("cases.json").read_bytes()
    return (
        parse_documents(json.loads(corpus)),
        json.loads(cases),
        {
            "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
            "cases_sha256": hashlib.sha256(cases).hexdigest(),
        },
    )


def _phrase(phrase: str, answer: str) -> bool:
    return (
        re.search(r"(?<!\w)" + re.escape(phrase.casefold()) + r"(?!\w)", answer.casefold())
        is not None
    )


def grade(case: dict, result: dict) -> dict:
    if case["expected_behavior"] == "abstain":
        correct = result["status"] == "abstained"
    else:
        correct = (
            result["status"] == "answered"
            and all(
                any(_phrase(phrase, result["answer"]) for phrase in group)
                for group in case["required_answer_groups"]
            )
            and not any(
                _phrase(phrase, result["answer"]) for phrase in case["forbidden_answer_terms"]
            )
        )
    gold_documents = {evidence["document_id"] for evidence in case["evidence"]}
    retrieved = {row["document_id"] for row in result["retrieved"]}
    context_documents = {source["chunk_id"].split(":", 1)[0] for source in result["context"]}
    supported = False
    for citation in result["citations"]:
        document_id = citation["chunk_id"].split(":", 1)[0]
        supported |= any(
            evidence["document_id"] == document_id
            and (evidence["quote"] in citation["quote"] or citation["quote"] in evidence["quote"])
            for evidence in case["evidence"]
        )
    return {
        "correct": correct,
        "gold_document_count": len(gold_documents),
        "retrieved_gold_documents": len(gold_documents & retrieved),
        "context_gold_documents": len(gold_documents & context_documents),
        "gold_support_overlap": supported if result["status"] == "answered" else None,
    }


def run_cases(rag: RAG, cases: list[dict]) -> list[dict]:
    records = []
    for case in cases:
        result = rag.ask(case["question"])
        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "expected_behavior": case["expected_behavior"],
                "gold": case,
                "actual": result,
                "grade": grade(case, result),
            }
        )
    return records


def evaluate(split: str = "evaluation", model_dir: Path | None = None) -> dict:
    if split not in {"development", "evaluation"}:
        raise ValueError("split must be development or evaluation")
    from .llm import LLMClient

    documents, benchmark, provenance = load_benchmark()
    encoder = Encoder(model_dir)
    index = build_index(documents, encoder)
    llm = LLMClient()
    rag = RAG(index, llm)
    records = run_cases(rag, benchmark[split])
    gold_count = sum(record["grade"]["gold_document_count"] for record in records)
    retrieved = sum(record["grade"]["retrieved_gold_documents"] for record in records)
    context = sum(record["grade"]["context_gold_documents"] for record in records)
    citation_cases = [
        record for record in records if record["actual"]["citation_validation"]["applicable"]
    ]
    valid_citations = sum(
        record["actual"]["citation_validation"]["valid"] is True for record in citation_cases
    )
    abstention_cases = [record for record in records if record["expected_behavior"] == "abstain"]
    correct_abstentions = sum(
        record["actual"]["status"] == "abstained" for record in abstention_cases
    )
    correct = sum(record["grade"]["correct"] for record in records)
    attempts = sum(record["actual"]["generation_attempted"] for record in records)
    elapsed = [record["actual"]["elapsed_seconds"] for record in records]
    return {
        "benchmark": benchmark["benchmark"],
        "split": split,
        "provenance": provenance,
        "embedding_model": encoder.identity,
        "embedding_runtime": encoder.runtime,
        "language_model": llm.identity,
        "language_runtime": llm.runtime,
        "configuration": {
            "top_k": DEFAULT_TOP_K,
            "chunk_size": 600,
            "overlap": 80,
            "minimum_retrieval_score": MIN_RETRIEVAL_SCORE,
            "context_utf8_bytes": MAX_CONTEXT_BYTES,
            "prompt_utf8_bytes": MAX_PROMPT_BYTES,
            "question_utf8_bytes": MAX_QUESTION_BYTES,
            "instructions_sha256": hashlib.sha256(INSTRUCTIONS.encode()).hexdigest(),
            "instruction_text": INSTRUCTIONS,
        },
        "metrics": {
            "answer_correctness": {
                "correct": correct,
                "denominator": len(records),
                "value": correct / len(records),
                "method": (
                    "required fact phrase groups with word boundaries and forbidden terms; "
                    "expected abstention must be explicit at model or retrieval-policy level; "
                    "runtime/malformed failures "
                    "are not correct abstentions"
                ),
            },
            "retrieval_recall_at_k": {
                "retrieved": retrieved,
                "denominator": gold_count,
                "value": retrieved / gold_count if gold_count else None,
            },
            "context_document_recall": {
                "included": context,
                "denominator": gold_count,
                "value": context / gold_count if gold_count else None,
            },
            "citation_validity": {
                "valid": valid_citations,
                "denominator": len(citation_cases),
                "value": valid_citations / len(citation_cases) if citation_cases else None,
                "scope": (
                    "schema-valid non-abstaining proposals, including rejected ID/quote provenance"
                ),
            },
            "expected_abstention": {
                "abstained": correct_abstentions,
                "model_abstained": sum(
                    record["actual"]["reason"] == "model_insufficient_or_conflicting_evidence"
                    for record in abstention_cases
                ),
                "retrieval_policy_abstained": sum(
                    record["actual"]["reason"] == "insufficient_retrieved_evidence"
                    for record in abstention_cases
                ),
                "denominator": len(abstention_cases),
            },
            "generation_attempts": attempts,
            "answered": sum(record["actual"]["status"] == "answered" for record in records),
            "abstained": sum(record["actual"]["status"] == "abstained" for record in records),
            "rejected": sum(record["actual"]["status"] == "rejected" for record in records),
            "observed_latency_seconds": {
                "samples": len(elapsed),
                "total": sum(elapsed),
                "mean": sum(elapsed) / len(elapsed),
                "maximum": max(elapsed),
            },
            "failed_case_ids": [
                record["id"] for record in records if not record["grade"]["correct"]
            ],
        },
        "records": records,
    }
