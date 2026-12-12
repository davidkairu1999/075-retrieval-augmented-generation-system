# Retrieval-Augmented Generation System — Project 075

A local RAG laboratory that retrieves fictional workshop documents with genuine pretrained MiniLM embeddings and asks a small quantized Qwen model to return a structured answer with verbatim evidence. Citation and quote validation reject malformed or unsupported references; they do not prove that an answer is semantically correct.

The application has no external tools or action execution. Its model input consists of the question, instructions and bounded retrieved text. Personal documentation review, code walkthrough and independent practice remain pending.

## Install

Use Python 3.12. Install the independent package before running its model setup utilities. Python dependencies are pinned and hash-locked. Explicit model/runtime setup is documented in [model provenance](docs/model.md); the application does not silently obtain missing artifacts.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-dev.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
export PROJECT100_MODEL_DIR="$PWD/.cache/model"
.venv/bin/python -c "from localrag.encoder import ensure_model, model_directory; ensure_model(model_directory())"
.venv/bin/python scripts/setup_runtime.py
```

## Ingest, ask and evaluate

After the explicit model/runtime setup in [model.md](docs/model.md), keep the verified embedding cache selected with `PROJECT100_MODEL_DIR`. The wrapper starts its own verified loopback runtime, passes its verified model identity to the command, and stops that owned runtime on exit. It refuses an occupied port instead of controlling the existing service.

```sh
mkdir -p .scratch
.venv/bin/localrag ingest --output .scratch/index.json
.venv/bin/python scripts/with_runtime.py -- .venv/bin/localrag ask --index .scratch/index.json --question "How many days are Harbor Lab archive snapshots retained?" --top-k 3
.venv/bin/python scripts/with_runtime.py -- .venv/bin/localrag evaluate --split development --output .scratch/development.json
.venv/bin/python scripts/with_runtime.py -- .venv/bin/localrag evaluate --split evaluation --output .scratch/evaluation.json
.venv/bin/python scripts/with_runtime.py -- .venv/bin/localrag demo
```

The current runtime setup supports the pinned existing macOS installation and Linux x86_64 archive described in [model.md](docs/model.md). It does not install or update a macOS application or create a local global identity. An explicit `--model-dir DIR` selects the embedding cache. `ingest --corpus FILE` accepts a custom synthetic JSON list of `{id,title,text}` records (bounded to 1.2 MB before parsing); the bundled corpus is the default. Frozen evaluation always uses its packaged corpus and labels. The persisted numeric JSON index binds chunk text/offsets, embedding identity, dimensions and a payload hash. It contains no pickle or executable code. Use scratch paths for generated indexes and reports; writing a fresh report does not replace the published frozen baseline. Generation returns `answered`, `abstained` or `rejected` with diagnostics and evidence; rejected output does not become a successful abstention.

## Evaluation and scope

The [frozen synthetic benchmark](docs/dataset.md) contains 12 short fictional documents, two separate development examples and ten held-out cases. Its labels were authored independently before any retrieval or language-model quality run. Seven cases expect an answer; three expect explicit abstention, including two unknown facts and an unresolved contradiction. Prompt selection uses the development split only.

[Evaluation](docs/evaluation.md) separates retrieval recall, gold fact/rubric match, evidence support, citation validity, abstention and observed latency. Full actual responses and failures are retained. Deterministic failure-path tests verify software behavior; they are not a substitute for genuine inference or evidence of model quality. These tiny synthetic cases do not establish production accuracy or general prompt-injection resistance.

## Observed held-out result

Real retrieval found 9/9 gold document links, but the ten-case run matched only 5/10 fixed fact/abstention rubrics. Eight proposals passed citation/quote provenance; two were rejected for invalid quotes. None of the three required explicit abstentions succeeded. One answer fabricated a support guarantee and another selected one side of a contradiction despite citing both sources. A price answer acknowledged missing information but used the wrong abstention flag. [All outcomes and raw responses](docs/evaluation.md) are retained. Citation validity does not guarantee factual correctness.

## Verify and learn

With setup complete, run software checks and the real installed-package demo under the owned runtime wrapper:

```sh
mkdir -p evidence .scratch/build-temp
.venv/bin/ruff check localrag tests scripts
.venv/bin/ruff format --check localrag tests scripts
.venv/bin/pytest --cov=localrag --cov-branch --cov-report=term-missing --cov-report=json:evidence/coverage.json --junitxml=evidence/tests.xml
.venv/bin/python -m pip check
.venv/bin/python -m pip_audit -r requirements-dev.txt --require-hashes --disable-pip --format json --output evidence/tooling-audit.json
TMPDIR="$PWD/.scratch/build-temp" .venv/bin/python -m build --no-isolation
.venv/bin/python scripts/with_runtime.py -- .venv/bin/python scripts/verify_wheel.py
```

[Architecture](docs/architecture.md), [learning guide](docs/learning-guide.md), [verification](docs/verification.md) and [project report](docs/project-report.md) explain the implementation and measured limitations. The reserved challenge is to add reranking and compare retrieval and answer quality against the same frozen cases. It is unimplemented.
