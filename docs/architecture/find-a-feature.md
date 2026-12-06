# Find a Feature

Navigate directly from any user capability to its subsystem, file, and entry symbols.

| Feature / Capability | Subsystem | File / Module | Key Entry Symbols |
| --- | --- | --- | --- |
| CLI & shell wrapper | Launcher / CLI | `launch.sh`, `scripts/launch/*.sh`, `crates/clara-soul/src/cli/` | `main.rs::main`, `cli::run`, `cmd_diagnostics`, `cmd_chat`, `cmd_bench` |
| Turn orchestration (8-step pipeline) | Coordinator | `crates/clara-soul/src/coordinator/` | `SoulCoordinator::handle_turn`, `handle_turn_streaming`, `prepare_turn_context` |
| Inference scheduling & priority | Adapter | `crates/clara-soul/src/adapter/scheduler.rs` | `SharedInferenceScheduler::submit_streaming`, `should_background_yield` |
| Local HF / Dreadnought inference | Adapter / Dreadnought | `crates/clara-soul/src/adapter/dreadnought*.rs`, `crates/dreadnought/src/` | `DreadnoughtInferenceBackend::from_hf_dirs`, `DreadnoughtServingEngine::serve_speculative_streaming` |
| OpenAI / llama.cpp / Ollama streaming | Adapter | `crates/clara-soul/src/adapter/{openai,openai_stream,sse}.rs` | `OpenAiCompatibleSseBackend`, `SseUtf8Decoder` |
| Configuration & hot-reloadable persona | Config | `crates/clara-soul/src/config/{settings,paths,persona}.rs` | `SoulConfig::load_from_path`, `PersonaManager::reload`, `expand_home_path` |
| Memory (Current / Context / Short / Long) | Memory | `crates/clara-soul/src/memory/` | `CurrentMemory`, `assemble_context`, `ShortTermMemory::page_turns`, `LongTermMemory` |
| Corrections & forget governance | Memory | `crates/clara-soul/src/memory/{corrections,governor}.rs` | `LongTermMemory::record_correction`, `RetentionGovernor::forget_item` |
| Hybrid retrieval (FTS5 + USearch + RRF) | Retrieval | `crates/clara-soul/src/retrieval/{hybrid,vector_index}.rs` | `HybridRetriever::search`, `VectorIndex`, `rebuild_vector_index_atomic` |
| Embeddings (ONNX / HTTP / Lexical) | Embeddings | `crates/clara-soul/src/embeddings/` | `FastEmbedProvider`, `HttpEmbeddingProvider`, `LexicalOnlyProvider` |
| Recall beacons | Beacons | `crates/clara-soul/src/beacons/{store,selector}.rs` | `BeaconStore::upsert_beacon`, `select_beacons`, `invalidate_for_source` |
| Document ingestion & sandbox security | Library | `crates/clara-soul/src/library/ingest_*.rs` | `scan_and_ingest_directory`, `ingest_single_file`, `canonicalize_confined` |
| PDF / DOCX / XLSX / HTML / ODT extraction | Library | `crates/clara-soul/src/library/extract_*.rs` | `extract_pdf`, `extract_docx`, `extract_spreadsheet`, `extract_html`, `extract_odt` |
| File watcher & background daemon | Library | `crates/clara-soul/src/library/{watcher,daemon,daemon_worker}.rs` | `LibraryDaemon::start`, `trigger_reconcile`, `shutdown` |
| Claim verification (CoVe) | Verification | `crates/clara-soul/src/verification/{cove,claim_check,report}.rs` | `CoVeVerifier::verify_turn`, `check_single_claim`, `EvidenceReport` |
| Units / dates / polarity / operational guard | Verification | `crates/clara-soul/src/verification/{quantities,dates,polarity,operational_*}.rs` | `parse_quantity`, `dates_match`, `OperationalTruthGuard::check_parsed_claim` |
| SQLite store & LZ4 record framing | Storage / Codec | `crates/clara-soul/src/{storage,codec}.rs` | `SoulStore::open`, `encode_record`, `decode_record` |
| Hugging Face resumable model downloader | Download | `crates/clara-soul/src/download/{mod,http,transfer}.rs` | `download_hf_repo_blocking`, `verify_sha256` |
| Programmatic diagnostics & benchmarks | Diagnostics / Bench | `crates/clara-soul/src/{diagnostics,bench}/` | `run_diagnostics_with_llm`, `run_benchmarks`, `run_throughput_benchmarks` |
| Line-limit check (`<= 499` lines) | Tooling | `crates/clara-soul/src/bin/check_lines.rs` | `./launch.sh check-lines` |
