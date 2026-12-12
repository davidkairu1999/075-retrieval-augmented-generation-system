"""Independent ingestion, grounded question answering and frozen local evaluation."""

import argparse
import json
import sys
from pathlib import Path

from .encoder import Encoder
from .evaluation import evaluate, load_benchmark
from .pipeline import RAG
from .retrieval import MAX_CORPUS_CHARS, build_index, load_index, parse_documents


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Local RAG with bounded context and checked citations."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser(
        "ingest", help="embed the bundled fictional corpus into a safe index"
    )
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--corpus", type=Path)
    ingest.add_argument("--model-dir", type=Path)
    ask = commands.add_parser(
        "ask", help="retrieve evidence and ask the independently started local model"
    )
    ask.add_argument("--index", type=Path, required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--model-dir", type=Path)
    evaluation = commands.add_parser("evaluate", help="run development or frozen evaluation cases")
    evaluation.add_argument("--split", choices=["development", "evaluation"], default="evaluation")
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--model-dir", type=Path)
    demo = commands.add_parser(
        "demo", help="run genuine RAG, preserve observations and clean temporary index"
    )
    demo.add_argument("--model-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "ingest":
            documents, _, provenance = load_benchmark()
            if args.corpus:
                with args.corpus.open("rb") as handle:
                    content = handle.read(MAX_CORPUS_CHARS * 6 + 1)
                if len(content) > MAX_CORPUS_CHARS * 6:
                    raise ValueError("corpus file exceeds byte limit")
                documents = parse_documents(json.loads(content))
                import hashlib

                provenance = {"supplied_corpus_sha256": hashlib.sha256(content).hexdigest()}
            index = build_index(documents, Encoder(args.model_dir))
            index.save(args.output)
            result = {
                "chunks": len(index.chunks),
                "dimension": index.dimension,
                "model_identity": index.model_identity,
                "provenance": provenance,
            }
        elif args.command == "ask":
            from .llm import LLMClient

            index = load_index(args.index, Encoder(args.model_dir))
            result = RAG(index, LLMClient(), top_k=args.top_k).ask(args.question)
        elif args.command == "evaluate":
            result = evaluate(args.split, args.model_dir)
            if args.output:
                args.output.write_text(json.dumps(result, indent=2) + "\n")
        elif args.command == "demo":
            from .demo import run_demo

            result = run_demo(args.model_dir)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
