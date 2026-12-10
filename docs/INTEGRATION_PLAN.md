# Integration & Verification Plan (`docs/INTEGRATION_PLAN.md`)

## 1. Build & Dependency Verification
1. Author `Cargo.toml` pinning `bhava = "2.0.0"`, `palace-rs = "0.20.16"`, `parakeet-rs = "=0.3.3"`, `kokoro-micro = "1.3.0"`, `rusqlite = "0.43"`, `eframe = "0.38"`, `egui_plot = "0.39"`, `reqwest = "0.13"`.
2. Run `cargo check` and `cargo tree -d` to verify zero version splits on `ort` (`=2.0.0-rc.11`) and `libsqlite3-sys`.

## 2. Implementation Sequence
1. `configuration` + `persistence` (SQLite migrations + `PersonaStateRepository` + `SqliteBhavaStore`).
2. `core` (`Persona`, validation/sanitization, 8-layer `PromptComposer`, conversation/state models).
3. `application::events` (`AppEventBus`).
4. `personality::bhava` (`BhavaAuthority`, `BhavaAdapter`, `EmotionalEventInterpreter`).
5. `memory::palace` (`EmbeddedPalaceAdapter`, `McpPalaceClient`, strict persona isolation).
6. `memory::memoria` (`MemoriaRestClient`, `MemoriaMcpClient`, versioning/snapshots/branches/governance).
7. `memory::orchestrator` (`PersonaContinuityOrchestrator` with all 12 operations & outbox recovery).
8. `inference` (`OpenAiCompatibleClient` HTTP/SSE) + `application::orchestration` (21-step `ConversationPipeline`).
9. `audio` (`devices`, `capture` with VAD & resampling, `playback` with interruption, `ParakeetSttEngine`, `KokoroTtsEngine`).
10. `ui` (`eframe` desktop app + all 6 panes including complete Persona State Inspector A–G).
11. `scripts/` + `docker-compose.memoria.yml`.

## 3. Automated Test Strategy
- **Unit & Integration Tests (`cargo test --all-targets`):**
  - `tests/bhava_tests.rs` — real `bhava` traits, PAD/6-axis mood, decay, appraisal, regulation, `GrowthLedger`, `Relationship`, `SqliteBhavaStore`.
  - `tests/palace_tests.rs` — real `palace-rs` drawers, verbatim provenance, diaries, KG triples, cross-persona isolation, restart persistence.
  - `tests/memoria_tests.rs` — protocol-accurate local Axum Memoria contract server verifying `/health`, `/v1/memories/idempotent`, `/v1/memories/retrieve`, `/v1/memories/query`, `/v1/snapshots*`, `/v1/branches*`, `/v1/governance`, duplicate prevention, and outage queueing/recovery; plus JSON-RPC 2.0 MCP client test.
  - `tests/orchestrator_and_authority_tests.rs` — all 7 canonical authority invariants, prompt injection defense, crash recovery, outbox reconciliation.
  - `tests/inspector_tests.rs` — real `InspectorSnapshot` verification (Bhava vs Memoria separation, Palace drilldown, honest missing data, persona switching).
  - `tests/audio_tests.rs` — audio resampling, VAD, WAV roundtrip, sentence chunking, cancellation, error paths without fake transcripts; plus `#[ignore]` live ONNX model tests for Parakeet & Kokoro.
  - `tests/multi_persona_e2e.rs` — 3 distinct personas through full 21-step conversations (against local SSE LLM test server + real Bhava + real Palace + Memoria contract server), shutdown, restart, reactivation, repeated switching, and independent Palace & Memoria outages + recovery.

## 4. Acceptance Gates
1. `cargo check --all-targets` passes with 0 errors.
2. `cargo test --all-targets` passes 100% of core unit, integration, and E2E tests.
3. `cargo clippy --all-targets` passes cleanly.
4. `cargo build --release` builds `target/release/clara` and `clara --health-check` runs cleanly.
5. `docs/IMPLEMENTATION_REPORT.md` records verified locations, test outputs, and honest hardware/model status.
