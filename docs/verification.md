# Verification

Release verification must report actual lint, tests, coverage, dependency audit, source/wheel builds and an isolated installed-package demonstration. Real model integration and benchmark quality are separate from deterministic software fixtures. Counts and pass status are sealed only after the corresponding commands complete.

The frozen source corpus and case labels are hashed before evaluation. The final inference receipt must retain the actual model/runtime identity, prompt/settings, all case outcomes and failures. Development prompts are chosen using only two development cases before held-out evaluation. The held-out labels never become model input.

Owned runtime shutdown, temporary-index cleanup and installed-wheel environment cleanup must be recorded from observations. Persistent verified model caches may be retained and must be disclosed rather than presented as deleted. No statement about an unrelated existing model server is inferred from project-local cleanup alone.

## Observed inference evidence

The first held-out evaluation is complete in [evaluation.json](evaluation.json), with [all-case annotations](case-review.json) and a [pre-held-out configuration freeze](selected-configuration.json). Gold fact/rubric match was 5/10, retrieval/context document recall 9/9 links, citation provenance 8/10, and required explicit abstention 0/3. These weak model results remain unchanged even if software checks pass.

The [owned evaluation runtime receipt](evaluation-runtime.json) records successful child execution, the exact imported manifest digest, owned process exit and listener closure. Local artifact paths are omitted from that public summary; verified project caches remain. It does not establish preservation of unrelated servers or all global state. Installed-wheel demo and temporary-environment cleanup are separate release checks and must be sealed from their actual run.

## Recorded authoring verification — 2026-12-12 (America/New_York)

The full quality runner passed: Ruff lint and format, pytest, dependency consistency, hash-locked dependency audit, source/wheel builds, and a clean installed-wheel demonstration.

- Tests: 170 collected, 0 failures, 0 errors, 0 skipped.
- Statements: 933/1137 (82.06%).
- Branches: 305/410 (74.39%).
- Combined coverage: 80.03%.
- Dependency audit: 67 distributions, 0 known findings at audit time.
- Installed wheel: verified package import from isolated environment; real synthetic demo passed; temporary wheel environment removed.

Machine-readable measurements: [quality.json](quality.json). Actual captured demonstration: [demo.txt](demo.txt). This authoring evidence is distinct from Linux GitHub Actions; the batch release checkpoint records the matching published SHA and successful CI run. Dependency audit coverage does not constitute a complete native-library or container image security assessment. Personal documentation review, code walkthrough and independent practice remain pending.

The clean installed-wheel run independently reproduced the first-run case outcomes using the unchanged frozen configuration; its separate [full evaluation](installed-wheel-evaluation.json) retains its own latency observations. The [release runtime receipt](release-runtime.json) confirms that the owned command process group, model process and listener closed successfully. The local package receipt describes the package built before this evidence seal; final committed documentation is rebuilt and verified in Linux CI.
