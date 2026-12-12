# Learning guide

All personal learning remains pending. Implementation and measured verification do not imply that the learner has reviewed the documentation, understood the code or independently extended it.

1. **Pending documentation review:** distinguish embedding retrieval, context construction and local generation; explain how a real quote can coexist with an unsupported conclusion.
2. **Pending source walkthrough:** trace one question through chunk IDs, vector scores, context budgets, prompt assembly, response parsing and citation checks. Identify which components can reject a response and why rejection is not a successful model abstention.
3. **Pending evaluation walkthrough:** reconstruct the denominators from the frozen case file. Explain why unknown-answer cases have no gold retrieval target, why the conflict case has two, and why phrase matching is narrower than semantic correctness.
4. **Pending failure analysis:** inspect every retained failure and abstention. Separate retrieval misses, missing required facts, malformed responses, invalid quotes and unresolved conflicting evidence before proposing a fix.
5. **Pending independent challenge:** add a reranking stage and compare retrieval and answer quality on the unchanged frozen cases. Preserve this baseline, record the new settings before evaluation, and report regressions as well as improvements.

The reranking challenge is reserved and unimplemented. Do not mark learning complete until documentation review, a personal walkthrough and an independently implemented change have actually been verified.
