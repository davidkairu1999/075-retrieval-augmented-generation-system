# Model and runtime provenance

Two real pretrained models serve different roles. Artifacts are obtained explicitly and checked by immutable revision, byte size and SHA-256. No remote model custom code or pickle loading is required. Neither model is fine-tuned in this project; the fictional corpus is supplied at inference.

| Role | Upstream model | Revision | Representation |
| --- | --- | --- | --- |
| Sentence encoder | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | FP32 ONNX, 384 dimensions |
| Local generator | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `9217f5db79a29953eb74d5343926648285ec7e67` | `qwen2.5-0.5b-instruct-q4_k_m.gguf`, Q4_K_M |

Both upstream models identify Apache-2.0 licensing. Weights are downloaded separately and excluded from the repository; preserve the upstream license and attribution when redistributing. Exact encoder details are in [embedding-provenance.json](../localrag/embedding-provenance.json); [llm-provenance.json](../localrag/llm-provenance.json) records generator, runtime, license and isolation details with upstream links. The local generation tokenizer is Qwen2 embedded in the GGUF and covered by that artifact's hash; it is distinct from the encoder's `tokenizers` library.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| MiniLM `onnx/model.onnx` | 90,405,214 | `6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452` |
| MiniLM `tokenizer.json` | 466,247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| Qwen Q4_K_M GGUF | 491,400,032 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |

## Explicit setup and runtime ownership

Follow the [README install commands](../README.md). The encoder helper downloads only its pinned ONNX/tokenizer pair. `scripts/setup_runtime.py` obtains/verifies the GGUF and runtime. No missing model is silently obtained by an embedding or generation request.

On the verified macOS host, setup reads the installation reached through `/usr/local/bin/ollama` and requires binary SHA-256 `4c36b256b7114b5170fa8cb6f5bfc9a59a43621e9d5cf5fccc944a072b84f9f1`. It does not install, update or restart the application. Local startup requires an existing Ollama identity and refuses to initialize global local keys. An absent or differently pinned installation is an explicit prerequisite failure, not an automatic repair.

On Linux x86_64, setup explicitly downloads the Ollama 0.40.19 release archive `ollama-linux-amd64.tar.zst` (1,649,689,331 bytes; SHA-256 `8eb99f9dd91c82f4c51a2c891415bfbdf07bd43f627d82514c47dfd613d2070f`) and extracts the selected CPU runtime files into the project cache. The archive is verified before extraction. Other host platforms are outside the current setup contract. Runtime downloads, extracted files and imported model blobs require additional disk beyond the original GGUF; the cache is intentionally persistent.

`scripts/with_runtime.py -- COMMAND...` requires port `127.0.0.1:11475` to be unused, starts an owned server session and imports the verified GGUF as `project100-qwen075:latest`. The model layer hash must match the GGUF, the running version must be 0.40.19, and the inventory digest must match the actual imported manifest. The wrapper passes that manifest digest to the child. Generation accepts only this fixed local endpoint/model, checks version and inventory again, disables proxy inheritance and follows no redirects. These are local trust boundaries, not a claim that another untrusted process on the same machine cannot interfere.

The server uses a project-owned model store, cloud disabled, one parallel request, one loaded model, queue limit two, 2,048 context tokens and zero keep-alive. Generation requests are CPU-only with two threads, temperature zero, seed 75 and at most 192 output tokens. The client uses explicit ChatML framing and a JSON schema; supplied reserved role tokens are rejected. It accepts no external schema references. The default overall HTTP/generation deadline is 30 seconds; process setup and cleanup are separate. Generated text is limited to 4,096 bytes and the complete backend response to 65,536 bytes. A reported exhausted token budget, malformed JSON, schema failure or incompatible runtime is rejected and retains an error receipt.

The wrapper stops only its owned process group and records whether its process and listener exited. Verified caches remain. Raw server/import logs are suppressed; deliberate synthetic evaluation artifacts separately retain raw model outputs for review. On the ephemeral GitHub-hosted runner only, any identity files newly created by that owned run are tracked and removed if their identity is unchanged; existing local identity files are not modified by this lifecycle. Actual cleanup observations are separate evidence, not inferred from these code paths.

## Encoder settings and quality limits

The encoder uses ONNX Runtime 1.32.0, `tokenizers` 0.23.3 and NumPy 2.5.5, CPU provider with one intra/inter-op thread, batches of eight, at most 256 tokens including special tokens, attention-mask mean pooling and L2 normalization. The actual installed versions are also retained in inference receipts. Long text can be truncated; cosine similarity is not calibrated answer confidence.

The small Qwen model may produce malformed, incomplete or factually wrong answers. A valid quotation proves only that text came from the supplied context. It does not certify every answer claim, settle contradictory sources or establish prompt-injection resistance. Fixed seed and temperature aid repeatability but are not a cross-platform bit-identical generation guarantee. The held-out synthetic benchmark reports observed outcomes rather than assuming quality from model identity or tests.
