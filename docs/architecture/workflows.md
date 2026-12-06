# Core Runtime Workflows

## 1. Interactive Chat Turn (`SoulCoordinator::handle_turn_streaming`)

1. **Validate & Prepare** (`coordinator/turn_prepare.rs`):
   - Enforce `MAX_USER_INPUT_BYTES` (512 KiB) and non-empty message.
   - Snapshot `PersonaManager` revision (`config/persona.rs`).
   - Persist `AcceptedUser` turn + learning outbox record in SQLite (`memory::LongTermMemory::record_turn_with_outbox`) and checkpoint (`CurrentMemory::save_checkpoint`).
   - Load bounded prior turns (`ShortTermMemory::page_turns`), run scoped `HybridRetriever::search` (FTS5 + optional `VectorIndex` via RRF), and select budget/cycle-bounded `RecallBeacon`s (`beacons::select_beacons`).
   - Fit system policy, persona, beacons, history, retrieved evidence, and current prompt inside the backend context window (`memory::assemble_context`).
2. **Schedule & Stream** (`coordinator/turn_stream.rs` + `adapter/scheduler.rs`):
   - Submit `InferencePriority::Interactive` request through `SharedInferenceScheduler`.
   - Suppress unverified `TextDelta` streaming before CoVe in `Strict` mode or `Adaptive` mode when doc evidence, verification triggers, or operational evidence triggers apply.
   - Persist `TurnStatus::InterruptedReply` without voicing on `CancellationToken` abort.
3. **Verify & Commit** (`verification/cove.rs` + `verification/operational_*.rs`):
   - Execute bounded CoVe verification (`extract_claims` -> deterministic numeric/unit/date/polarity/quote checks -> `OperationalTruthGuard` -> independent QA via `ScheduledVerificationClient` -> post-revision verification).
   - Isolate rejected drafts (`TurnStatus::RejectedDraft`), persist accepted assistant turn, drain outbox, clear checkpoint, emit `Citation` / `Completed`, and forward ONLY accepted text to `voice_tx`.

## 2. Document Ingestion & Watch Daemon (`library/`)

1. Confine path traversal inside canonical root (`ingest_prep::canonicalize_confined`, rejecting `..` & symlink escapes as `PathEscape`).
2. Dispatch extractors by type (`extract_pdf_docx.rs`, `extract_tables_chunk.rs`, `extract_html.rs`, `extract_odt.rs`), labeling image-only PDFs as `needs_ocr` and zip-bombs/corrupt files explicitly.
3. Publish chunk + FTS5 rows transactionally (`ingest_publish.rs`), mark missing files unavailable without erasing history, and update via debounced `notify` events (`watcher.rs`, `daemon.rs`, `daemon_worker.rs`).

## 3. CLI & Launcher (`launch.sh` -> `scripts/launch/` -> `src/cli/`)

`launch.sh` resolves `ROOT_DIR` (handling symlinks), normalizes caller-relative env/CLI paths (`resolve_caller_path`), selects Cargo profile (`--release` default for `bench`, `throughput`, `download`), and delegates to `clara-soul` subcommands or `dreadnought`.
