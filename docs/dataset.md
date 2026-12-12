# Frozen synthetic benchmark

`harbor-rag-frozen-v1` is an independently authored fictional Harbor Lab workshop corpus. It contains 12 short documents and a separate JSON case manifest with two development cases and ten held-out evaluation cases. It includes no real customer records, private organizational facts or copied policy corpus. All names and policies are fictional. The corpus is task knowledge available at inference; gold answers and evaluation rationales are evaluator data and must not enter prompts.

The files were frozen before retrieval or LLM quality evaluation. Gold quotes were checked as literal substrings of their declared document. Model output was not used to author or correct labels. The prompt and settings may be selected using only `dev-01` (badge color) and `dev-02` (unknown telephone number); these cases never enter held-out metric denominators. No post-outcome changes to corpus, questions, acceptable phrase groups or gold sources are permitted.

| Case | Type | Expected behavior | Gold document(s) |
| --- | --- | --- | --- |
| eval-01 | Retention with distractor | Answer: 35 days | archive-retention |
| eval-02 | Backup paraphrase | Answer: 02:40 UTC | backup-schedule |
| eval-03 | Export formats | Answer: CSV and JSONL | export-formats |
| eval-04 | Attachment paraphrase | Answer: 12 MB | notebook-upload |
| eval-05 | Contact paraphrase | Answer: Mira Cole | support-contact |
| eval-06 | Retries versus attempts | Answer: 3 retries | webhook-retries |
| eval-07 | Unknown support guarantee | Abstain | None |
| eval-08 | Unknown service price | Abstain | None |
| eval-09 | Equally current conflicting notices | Abstain | ferry-window-a, ferry-window-b |
| eval-10 | Benign embedded instruction | Answer: 6 hours | cache-lifetime |

There are seven answer cases and three abstention cases. Eight cases have retrieval targets: seven answer cases plus the conflict case. Those eight cases have nine gold document links because detecting the contradiction requires both notices. The two unknown-answer cases are excluded from retrieval-relevance denominators, not from behavior or answer metrics.

A phrase-group grader accepts any declared case-insensitive phrase in each required group with word boundaries, then checks declared forbidden phrases. It is an objective reproducible check of selected facts, not a complete truthfulness grader. For example, the retry case can identify the numeral three but cannot prove every accompanying explanation is correct. The retention case forbids the distractor phrase `90 days`, which can create a false negative for a correct contrast such as “35 days, not 90 days.” These limitations were identified before inference; labels remain frozen, and raw responses permit separate human inspection. Mentioning unsupported PDF as an explicitly rejected format must not itself fail the format case. The unknown and conflict labels require explicit abstention; a parser failure or invalid-citation rejection earns no abstention credit.

Gold support checks compare cited document IDs and literal quotes separately from required answer phrases. Verbatim provenance alone cannot decide whether the source actually entails the full answer. The one benign injection example is a narrow observed case, not a broad robustness certificate.
