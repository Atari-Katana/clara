# Feature Preservation Matrix

| User Capability | Entry Point | Implementation | Persisted State / Side Effects | Verification Coverage |
| --- | --- | --- | --- | --- |
| Health diagnostics JSON | `./launch.sh diagnostics` / `clara-soul diagnostics` | `diagnostics::{run_diagnostics_with_llm, checks}` | Read-only check; temp dir cleaned up; JSON stdout | `diagnostics::tests::*`, `hf_qwen3_tests::*` |
| Interactive / streaming chat | `./launch.sh chat [--stream]` / `SoulCoordinator` | `coordinator::*`, `adapter::*`, `memory::*`, `verification::*` | SQLite `turns`, `outbox`, `current_checkpoints` | `coordinator::tests::*`, `streaming_tests::*`, `durability_tests::*` |
| Shared inference scheduling | `SharedInferenceScheduler::submit_streaming` | `adapter/scheduler.rs` (`Interactive > Verification > Background`) | Thread-safe queue + background yield signal | `scheduler_tests::*`, `scheduler_store_tests::*` |
| Dreadnought serving (BPE + Radix + RotorQuant + EAGLE-3) | `DreadnoughtInferenceBackend`, `./launch.sh dreadnought` | `adapter/dreadnought*.rs`, `crates/dreadnought/src/` | Model/KV state; token-id/logits/BPE parity | `dreadnought_tests::*`, `dreadnought/tests/*`, `hf_qwen3_tests::*` |
| OpenAI / llama.cpp / Ollama HTTP SSE | `OpenAiCompatibleSseBackend` (`--base-url`) | `adapter/{openai,openai_stream,sse}.rs` | HTTP requests; zero retry after stream start / tool call | `sse_tests::*`, `streaming_tests::*` |
| 4-layer memory & forget governance | `CurrentMemory`, `ShortTermMemory`, `LongTermMemory`, `RetentionGovernor` | `memory/{context,short_term,long_term,corrections,governor}.rs`, `codec.rs` | SQLite `memory_items`, `memory_fts`, `turns`, `forget_manifest` | `memory::tests::*`, `layers_tests::*`, `scheduler_store_tests::*` |
| Hybrid retrieval (FTS5 + USearch RRF) | `HybridRetriever::search`, `rebuild_vector_index_atomic` | `retrieval/{hybrid,vector_index}.rs`, `embeddings/*` | Atomic `.usearch` + `.meta.json` | `retrieval::tests::*`, `http_embed_tests::*`, `retrieval_tests::*` |
| Recall beacons | `BeaconStore::{upsert_beacon,select_beacons}` | `beacons/{store,selector}.rs` | SQLite `recall_beacons` | `beacon_tests::*` |
| Sandboxed document ingestion & daemon | `./launch.sh daemon`, `scan_and_ingest_directory` | `library/*` | SQLite `documents`, `document_chunks`, `doc_chunks_fts` | `library::tests::*`, `formats_tests::*`, `daemon_security_tests::*` |
| CoVe verification & operational truth guard | `CoVeVerifier::verify_turn`, `OperationalTruthGuard` | `verification/*` | `verification_cache`, isolated `RejectedDraft` turns | `verification::tests::*`, `cove_tests::*` |
| Hugging Face resumable downloader | `./launch.sh download`, `download_hf_repo_blocking` | `download/{mod,http,transfer}.rs` | Downloaded files + `.part` temp files | `download::tests::*`, `cli::tests::*` |
| Latency & throughput benchmarks JSON | `./launch.sh bench [n]`, `./launch.sh throughput [n]` | `bench/{latency,corpus_latency,throughput,throughput_soul}.rs` | Ephemeral temp dirs cleaned up; JSON stdout | `bench::tests::*`, baseline A/B/C runs |
| Line-limit check | `./launch.sh check-lines` | `src/bin/check_lines.rs` | Exit 0 iff every in-scope file <= 499 lines | `check_lines` unit tests + CI gate |
