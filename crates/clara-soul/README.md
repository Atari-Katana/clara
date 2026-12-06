# `clara-soul`

Clara's soul application layer: persistent 4-layer memory, hybrid FTS5 + USearch vector retrieval, local document ingestion, bounded Chain-of-Verification (CoVe), operational truth gating, Hugging Face model downloading, and unified serving integration with Dreadnought and OpenAI/llama.cpp/Ollama HTTP endpoints.

## Subsystems (`crates/clara-soul/src/`)

- [`main.rs`](src/main.rs) & `cli/` — Binary entrypoint (`default-run = "clara-soul"`) and CLI command handlers (`args.rs`, `commands.rs`).
- [`coordinator/`](src/coordinator/mod.rs) — `SoulCoordinator` 8-step turn lifecycle (`turn_prepare.rs`, `turn_stream.rs`, `library_ops.rs`).
- [`adapter/`](src/adapter/mod.rs) — `SharedInferenceScheduler` (`Interactive > Verification > Background`), `CancellationToken`, `SoulEvent` stream guard, `DreadnoughtInferenceBackend`, `OpenAiCompatibleSseBackend`, and `SseUtf8Decoder`.
- [`memory/`](src/memory/mod.rs) — 4 memory layers: Current (`CurrentMemory`), Context (`assemble_context`), Short-Term (`ShortTermMemory::page_turns`), Long-Term (`LongTermMemory`), corrections (`corrections.rs`), and `RetentionGovernor` (`governor.rs`).
- [`retrieval/`](src/retrieval/mod.rs) — `HybridRetriever` (scope-before-limit FTS5 + Reciprocal Rank Fusion) and atomic `VectorIndex` (`vector_index.rs`).
- [`embeddings/`](src/embeddings/mod.rs) — `FastEmbedProvider`, `HttpEmbeddingProvider`, and `LexicalOnlyProvider` fallback.
- [`beacons/`](src/beacons/mod.rs) — `BeaconStore` (`store.rs`) and cycle/budget-bounded `select_beacons` (`selector.rs`).
- [`library/`](src/library/mod.rs) — Sandboxed document ingestion (`ingest_scan.rs`, `ingest_prep.rs`, `ingest_publish.rs`), extractors (`extract_pdf_docx.rs`, `extract_tables_chunk.rs`, `extract_html.rs`, `extract_odt.rs`, `markup_common.rs`), file watcher (`watcher.rs`), and `LibraryDaemon` (`daemon.rs`, `daemon_worker.rs`).
- [`verification/`](src/verification/mod.rs) — CoVe pipeline (`cove.rs`, `claim_check.rs`, `report.rs`), deterministic unit/date/polarity normalization (`quantities.rs`, `dates.rs`, `polarity.rs`), and `OperationalTruthGuard` (`operational_types.rs`, `operational_parser.rs`, `operational_target.rs`).
- [`config/`](src/config/mod.rs) — TOML settings (`settings.rs`), safe path expansion (`paths.rs`), and hot-reloadable `PersonaManager` (`persona.rs`).
- [`download/`](src/download/mod.rs) — Resumable SHA-256 Hugging Face downloader (`http.rs`, `transfer.rs`).
- [`storage.rs`](src/storage.rs) & [`codec.rs`](src/codec.rs) — Serialized SQLite + FTS5 schema migrations and LZ4 envelope framing with CRC32/bounds checks.
- [`diagnostics/`](src/diagnostics/mod.rs) & [`bench/`](src/bench/mod.rs) — Programmatic diagnostics and latency/throughput benchmarks.
- [`bin/check_lines.rs`](src/bin/check_lines.rs) — First-party physical line-limit checker (`<= 499` lines).

## Tests & Feature Gates

- Default features compile with local ONNX dynamic loading + FTS5 + HTTP + Dreadnought; `--features test-utils` enables `ScriptedTestBackend` and `TestVectorEmbedder` for deterministic integration suites under [`tests/`](tests/).
