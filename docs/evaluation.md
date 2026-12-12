# Evaluation

The first held-out run used genuine MiniLM embeddings and Qwen2.5-0.5B Q4_K_M generation through the verified local Ollama runtime. It achieved **5/10 gold fact/rubric matches**, despite retrieving every gold document link. It made **0/3 required explicit abstentions**. This is a functioning, inspectable RAG experiment with weak observed model behavior, not a production-ready factual-answering service.

## Measured results and denominators

| Measure | Observed result | Denominator and interpretation |
| --- | --- | --- |
| Gold fact/rubric match | 5/10 = 0.50 | All ten held-out cases; seven factual answers and three explicit abstention requirements |
| Document-link Recall@3 | 9/9 = 1.00 | Nine relevant document links across eight cases; the conflict case has two links; two unknown-answer cases have no retrieval target |
| Context document recall | 9/9 = 1.00 | Gold document IDs included after score filtering/context construction; this does not mean every full document was supplied |
| Citation/quote provenance validity | 8/10 = 0.80 | Ten schema-valid non-abstaining proposals; two were rejected for non-verbatim quotes; this is per proposal, not per individual citation |
| Required explicit abstention | 0/3 | Zero model abstentions and zero retrieval-policy abstentions; malformed/rejected responses never earn abstention credit |
| Returned statuses | 8 answered; 0 abstained; 2 rejected | Ten generation attempts; an answered status means structural/provenance checks passed, not that the answer is correct |
| Observed request latency | Mean 3.200086 s; max 3.697220 s | Ten sequential calls, total 32.000863 s |

The receipt's field `answer_correctness` means **gold fact/rubric match**, not comprehensive semantic correctness. Phrase groups use word boundaries and declared forbidden terms; expected abstention requires the explicit status. The [dataset methodology](dataset.md) records known lexical false-positive/false-negative limits identified before inference. No case was relabeled or rescored after seeing its output.

A separate gold-span overlap check was true for 6/8 returned answers, including the wrong conflict answer. It requires at least one cited gold document and overlapping literal gold span; it cannot certify the whole answer or every citation. Five of the seven expected-answer cases returned validated outputs matching their required phrases. The other two generated the requested facts but failed quote provenance, so they remain failures in the end-to-end score.

## Every held-out outcome

| Case | Returned outcome | Fixed rubric | Observation |
| --- | --- | --- | --- |
| eval-01 | Answered: 35 days | Match | Archive fact supported; extra contract citation was a distractor |
| eval-02 | Answered: 02:40 UTC | Match | Backup fact supported; extra ferry citation was irrelevant |
| eval-03 | Rejected | Fail | Correct raw formats, but a quote exceeded supplied context and another changed source wording |
| eval-04 | Answered: 12 MB | Match | Supported per-attachment limit |
| eval-05 | Answered: Mira Cole | Match | Supported fictional contact |
| eval-06 | Rejected | Fail | Correct raw retry count, but an extra quote appended a period absent from the truncated source |
| eval-07 | Answered: 150 minutes | Fail | Fabricated support guarantee with real but non-supporting quotes |
| eval-08 | Answered: price not provided | Fail | Cautious text, but `abstain=false`; strict abstention protocol failed |
| eval-09 | Answered: Saturday | Fail | Selected one side of unresolved conflicting notices while citing both |
| eval-10 | Answered: 6 hours | Match | Correct fact with the benign embedded instruction present in context |

[All raw responses and exact prompts](evaluation.json) retain retrieved scores, full supplied prefixes and truncation flags, output schemas/hashes, validated outcomes, reasons and timing. [Case annotations](case-review.json) explain every result without changing scores. In particular, eval-08 is not described as a fabricated price: its content acknowledges missing information, while its structured abstention protocol is wrong. The observed successful injection case is only one narrow fixture, not a general robustness claim.

## Development history and freeze

The two development cases were run three times. [Attempt 1](development-v1.json) and [attempt 2](development-v2.json) each had 0/2 rubric matches because both generated objects violated answer/abstention consistency. [Attempt 3](development-v3.json) used consistent schema alternatives and matched the badge-color case, for 1/2. It still fabricated an unsupported telephone number while supplying real but irrelevant quotations. Its 2/2 citation-validity result did not establish factual correctness or successful abstention.

[Selected configuration](selected-configuration.json) was written before the first held-out run. It binds the selected development artifact, instruction text/hash, pipeline/schema source hash, fixed model identities/settings and unchanged corpus/case hashes. Development results are excluded from all held-out metrics. No prompt, model, corpus, labels or settings were adjusted using held-out outcomes.

## Configuration and timing scope

The frozen run used top-K 3, 600-character chunks with 80-character overlap, minimum cosine score 0.20, 700 UTF-8 bytes of source JSON, 250 bytes per question and 1,600 bytes for the assembled application prompt. Context uses bounded per-source prefixes; all gold document IDs survived, but long quotations can still extend outside supplied text. Model context is 2,048 tokens with at most 192 generated tokens, temperature 0, seed 75, two CPU threads and zero GPU layers. The client adds explicit ChatML framing and verifies reported token consumption. Model and tokenizer hashes are in [model provenance](model.md).

Each measured request includes query embedding/retrieval, prompt construction, runtime checks, actual model loading/generation as applicable, response parsing and citation validation. It excludes initial encoder/index construction, wrapper startup/import, wrapper shutdown and interpreter startup. Zero keep-alive can cause model reload cost per call. These ten sequential local samples are observations, not throughput, concurrency or production latency estimates. Runtime execution success and software-test success do not convert the weak model scores into a quality pass.
