# System Architecture (`docs/ARCHITECTURE.md`)

## 1. Architectural Vision: The Three-Pillar Identity Model

Clara is a stateful, multi-persona conversational AI desktop application built in asynchronous Rust. Each persona is an independent persistent entity whose identity is maintained across three strictly separated pillars coordinated by a single orchestration service:

```
+-----------------------------------------------------------------------------+
|                           Desktop UI (eframe / egui)                        |
|  Conversation | Persona Manager | Customization | State Inspector | Memory  |
+-----------------------------------+-----------------------------------------+
                                    | Async Command/Event Bridge (mpsc + EventBus)
+-----------------------------------v-----------------------------------------+
|                    Application Layer (ConversationPipeline)                 |
|  21-Step Pipeline | PromptComposer (8-layer) | LlmProvider (OpenAI SSE)     |
|  Audio: Parakeet STT (parakeet-rs) + Kokoro TTS (kokoro-micro) + PipeWire   |
+-----------------------------------+-----------------------------------------+
                                    | All memory & state operations go through:
+-----------------------------------v-----------------------------------------+
|                     PersonaContinuityOrchestrator                           |
|   Activation / Deactivation | Context Build | Event Processing | Recovery   |
+-------+---------------------------+--------------------------+--------------+
        |                           |                          |
        v                           v                          v
+---------------+         +-------------------+      +------------------------+
| BhavaAuthority|         |PalaceExperience   |      | MemoriaHistoryStore    |
| (bhava 2.0.0) |         |Store (palace-rs)  |      | (REST /v1/* & MCP)     |
|               |         |                   |      |                        |
| SOLE OWNER OF:|         | SOLE OWNER OF:    |      | SOLE OWNER OF:         |
| - Traits (15) |         | - Verbatim convs  |      | - Emotional trajectory |
| - MoodVector  |         | - Autobiographical|      | - Personality evolution|
| - Emotional   |         | - Session diaries |      | - Relationship history |
|   State       |         | - Knowledge graph |      | - Snapshots & branches |
| - Relationship|         | - Original sources|      | - Governance & diffs   |
|   live scores |         | - Hybrid/BM25 idx |      |                        |
+-------+-------+         +---------+---------+      +-----------+------------+
        |                           |                            |
        v                           v                            v
+---------------------------------------+            +------------------------+
| Local Transactional SQLite (WAL)      |            | Memoria Service        |
| - personas, conversations, messages   |            | (Remote / Self-hosted  |
| - bhava_* canonical persistence       |            |  MatrixOne / MCP)      |
| - pending_sync_ops (outbox)           |            +------------------------+
| - idempotency_receipts & audit log    |
| + Per-persona Palace DBs (<uuid>.db)  |
+---------------------------------------+
```

## 2. Module Layout

```
src/
├── main.rs                          # CLI/GUI entrypoint, tracing, health-check mode
├── lib.rs                           # Public library crate exports
├── configuration/                   # AppConfig, TOML persistence, strict validation
├── core/
│   ├── persona/                     # Persona identity, 3-part prompts, import/export validation
│   ├── prompts/                     # 8-layer PromptComposer & memory injection sanitization
│   ├── conversation/                # Conversation, ChatMessage, Turn metadata
│   └── state/                       # SubsystemHealth, StateIntegrityReport
├── persistence/
│   ├── migrations.rs                # Schema versioning (SQLite WAL)
│   ├── repository.rs                # PersonaStateRepository trait & Sqlite implementation
│   └── backup.rs                    # Full backup/restore & persona deletion policies
├── personality/
│   └── bhava/
│       ├── state_persistence.rs     # SqliteBhavaStore implementing bhava::store::BhavaStore
│       ├── event_interpreter.rs     # Sentiment + validated LLM proposal -> Bhava Appraisal
│       ├── state_authority.rs       # BhavaAuthority trait (sole emotional state authority)
│       └── adapter.rs               # BhavaAdapter implementation
├── memory/
│   ├── palace/                      # PalaceExperienceStore, EmbeddedPalaceAdapter, McpPalaceClient
│   ├── memoria/                     # MemoriaHistoryStore, MemoriaRestClient, MemoriaMcpClient
│   ├── persona/                     # PersonaMemoryNamespace & isolation policy
│   └── orchestrator/                # PersonaContinuityOrchestrator & all 12 operations
├── application/
│   ├── events/                      # Typed AppEventBus (12 mandatory event types)
│   ├── orchestration/               # 21-step ConversationPipeline
│   └── lifecycle/                   # Startup recovery & graceful shutdown coordinator
├── inference/                       # LlmProvider trait & OpenAI-compatible HTTP/SSE client
├── audio/
│   ├── devices.rs                   # PipeWire/PulseAudio device discovery (pactl)
│   ├── capture/                     # parec/pw-record capture, resampling, energy VAD
│   ├── playback/                    # paplay/pw-play streaming playback & interruption
│   ├── stt/parakeet/                # ParakeetSttEngine (parakeet-rs ONNX)
│   └── tts/kokoro/                  # KokoroTtsEngine (kokoro-micro ONNX)
└── ui/                              # eframe/egui desktop app & Persona State Inspector
```

## 3. Non-Negotiable Architectural Rules

1. **Zero Competing Truths:** Bhava owns present personality/emotion/relationship calculations; Palace owns verbatim autobiographical experience; Memoria owns versioned historical development.
2. **Orchestrator Gatekeeping:** UI, LLM pipeline, and persona manager interact with memory and emotional state solely through `PersonaContinuityOrchestrator` (and repository CRUD for static config).
3. **Async UI Isolation:** All inference, DB I/O, HTTP calls, and audio processing execute on a Tokio runtime off the `egui` render thread.
4. **Honest Health & Failure Handling:** Errors propagate via typed `thiserror` enums; subsystems report unhealthy until verified; outbox queues capture transient Palace/Memoria outages without stalling Bhava.
