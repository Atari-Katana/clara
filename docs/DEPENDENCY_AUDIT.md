# Dependency Audit (`docs/DEPENDENCY_AUDIT.md`)

**Project:** Stateful Multi-Persona AI Companion (`clara`)
**Target Environment:** Linux Fedora 44 (`x86_64`), `rustc 1.94.1`, `cargo 1.94.1`

---

## 1. Summary of Audited Dependencies & Integration Boundaries

| Subsystem | Upstream Repository / Crate | Selected Version / Protocol | Integration Boundary | License |
|---|---|---|---|---|
| **Bhava** | `MacCracken/bhava` (`bhava` on crates.io) | `bhava = "2.0.0"` (`features = ["presets", "tracing"]`) | Native Rust library + custom `BhavaStore` on `rusqlite 0.43` | `GPL-3.0-only` |
| **Palace-rs** | `AncientiCe/palace-rs` (`palace-rs` on crates.io) | `palace-rs = "0.20.16"` (`default-features = false`) | Native Rust library (`palace`) + optional MCP JSON-RPC 2.0 stdio client (`palace mcp`) | `MIT` |
| **Memoria** | `matrixorigin/memoria` (v0.5.3 workspace) | Typed HTTP REST (`/v1/*`) + MCP (`/mcp` HTTP / stdio) | REST API + MCP JSON-RPC 2.0 (`reqwest 0.13`) | `Apache-2.0` |
| **Parakeet STT** | NVIDIA Parakeet (`parakeet-rs` on crates.io) | `parakeet-rs = "=0.3.3"` | Native Rust ONNX inference (`ort =2.0.0-rc.11`) | `MIT OR Apache-2.0` |
| **Kokoro TTS** | `hexgrad/Kokoro-82M` (`kokoro-micro` on crates.io) | `kokoro-micro = "1.3.0"` | Native Rust ONNX inference (`ort =2.0.0-rc.11`) + built-in 9-lang G2P | `Apache-2.0` |
| **Local Storage** | `rusqlite` | `rusqlite = "0.43"` (`features = ["bundled", "hooks"]`) | Embedded SQLite (WAL mode, transactional outbox, migrations) | `MIT` |
| **Desktop GUI** | `eframe` / `egui` / `egui_plot` | `eframe = "=0.35.0"`, `egui = "=0.35.0"`, `egui_plot = "=0.36.0"` | Native Linux Wayland/X11/OpenGL desktop UI (pinned to `rustc 1.92` compatible release; `0.38`/`0.39` require `rustc 1.95`) | `MIT OR Apache-2.0` |
| **Audio I/O** | Linux PipeWire/PulseAudio CLI + `hound` | `parec` / `paplay` / `pactl` + `hound = "3.5"` | Subprocess PCM stream pipes + WAV codec | `Apache-2.0` |
| **LLM Backend** | OpenAI-compatible HTTP/SSE | `reqwest = "0.13"` (`json`, `stream`, `native-tls`) | HTTP REST `/v1/models`, `/v1/chat/completions` (SSE streaming) | — |

---

## 2. Detailed Subsystem Audit

### 2.1 Bhava (`bhava = "2.0.0"`)
- **Inspected Source:** `~/.cargo/registry/cache/.../bhava-2.0.0.crate`
- **Version Constraint Finding:** `bhava 2.1.0` specifies `rust-version = "1.100"`, which Cargo on `rustc 1.94.1` refuses to compile. `bhava 2.0.0` specifies `rust-version = "1.89"` (2024 edition) and compiles cleanly on `rustc 1.94.1`.
- **SQLite Feature Collision Avoidance:** Enabling `bhava/sqlite` pulls `rusqlite 0.39`, which conflicts with `palace-rs 0.20.16` (`rusqlite 0.43`, single `libsqlite3-sys` native link constraint). Therefore, we enable only `features = ["presets", "tracing"]` and implement `bhava::store::BhavaStore` directly against our `rusqlite 0.43` transactional connection.
- **Verified Public Modules & APIs:**
  - `bhava::traits`: `TraitKind` (15 traits across 4 `TraitGroup`s: Communication `Formality`, `Humor`, `Verbosity`, `Directness`; Emotional `Warmth`, `Empathy`, `Patience`; Cognitive `Confidence`, `Creativity`, `RiskTolerance`, `Curiosity`, `Skepticism`; Professional `Autonomy`, `Pedagogy`, `Precision`), `TraitLevel`, `PersonalityProfile` (`new`, `set_trait`, `get_trait`, `compose_prompt`, `behavioral_instructions`, `group_average`, `mutate_toward`).
  - `bhava::mood`: `MoodVector` (6 dimensions in `-1.0..=1.0`: `joy`, `arousal`, `dominance`, `trust`, `interest`, `frustration`), `EmotionalState` (`new`, `with_baseline`, `mood`, `baseline`, `decay_half_life_secs`, `last_updated`, `active_causes`, `state()`, `intensity()`, `apply_decay()` / `decay_elapsed()`, `nudge()`, `apply_trigger()`, `record_snapshot()`), `MoodState`, `MoodSnapshot`, `MoodHistory`, `MoodTrigger` (`trigger_praised`, `trigger_criticized`, `trigger_surprised`, `trigger_threatened`), `compose_mood_prompt`, `action_tendency`.
  - `bhava::archetype`: `IdentityLayer` (`Soul`, `Spirit`, `Brain`, `Body`, `Heart`), `IdentityContent`, `ArchetypeTemplate`, `list_templates`, `get_template`, `compose_identity_prompt`.
  - `bhava::appraisal`: `Appraisal`, `AppraisedEmotion`, `AppraisalResult`, `appraise`, `apply_appraisal`.
  - `bhava::regulation`: `RegulationStrategy`, `RegulatedMood`, `default_strategy`.
  - `bhava::growth`: `GrowthLedger` (`apply_emotion`, `apply_pressure`, `decay`, `apply_growth`).
  - `bhava::relationship`: `RelationshipType`, `Relationship` (`interact`, `decay`), `RelationshipGraph`.
  - `bhava::sentiment`: `analyze`, `analyze_sentences`, `SentimentResult`, `DocumentResult`.
  - `bhava::presets`: `PersonalityPreset`, `get_preset`, `list_presets`.
  - `bhava::store`: `BhavaStore` trait (`save_profile`, `load_profile`, `save_emotional_state`, `load_emotional_state`, `save_mood_history`, `load_mood_history`, `append_snapshot`, `load_snapshots`, `save_relationships`, `load_relationships`, `save_spirit`, `load_spirit`).

### 2.2 Palace-rs (`palace-rs = "0.20.16"`, library crate `palace`)
- **Inspected Source:** `~/.cargo/registry/cache/.../palace-rs-0.20.16.crate` and `AncientiCe/palace-rs`
- **Cargo Configuration:** `default-features = false` omits CLI dependencies (`clap`, `tracing-subscriber`).
- **Pinned Transitive Dependencies:** `rusqlite = "0.43"` (`bundled`, `hooks`), `ort = "=2.0.0-rc.11"`, `ndarray = "0.17"`, `reqwest = "0.13"` (`native-tls`).
- **Verified Public APIs:**
  - `palace::db::open` / `open_in_memory`
  - `palace::config::PalaceConfig`
  - `palace::palace::{Palace, PalaceBuilder, PalaceSearchResult}`: `open`, `open_paths`, `open_in_memory`, `search_with_provenance`, `search_filtered`, `add_memory`, `drawer_count`, `kg_query`, `kg_query_as_of`, `kg_add_triple`, `kg_stats`.
  - `palace::store`: `Drawer`, `SearchResult`, `DrawerFilter`, `add_drawer`, `add_drawer_with_id`, `get_drawer`, `list_drawers`, `update_drawer_content`, `delete_drawer`, `drawer_id`, `diary_id`, `upsert_wing`, `list_wings_registry`.
  - `palace::ranker`: `hybrid_search`, `hybrid_search_in`, `HybridResult` (supports `query_vec: Option<&[f32]>` for offline BM25 fallback when ONNX embedding weights are not cached locally).
  - `palace::knowledge_graph`: `Triple`, `KgStats`, `add_entity`, `add_triple`, `query_entity`, `query_relationship`, `timeline`, `stats`, `invalidate`.
  - `palace::mcp_server`: Exposes stdio JSON-RPC 2.0 tools (`palace_status`, `palace_list_wings`, `palace_create_wing`, `palace_get_drawer`, `palace_list_drawers`, `palace_update_drawer`, `palace_diary_write`, `palace_diary_read`, `palace_kg_stats`, `palace_traverse`, etc.).
- **Local Embedding Model Note:** `palace::embedder` uses `hf-hub` + `ort` to load `all-MiniLM-L6-v2` lazily. In offline/sandbox environments without cached MiniLM ONNX weights, `embed_query` returns an error; our adapter explicitly attempts `search_with_provenance` first and falls back to `ranker::hybrid_search(..., None, ...)` (BM25) while recording the exact retrieval mode in provenance (`"palace_hybrid_vector_bm25"` vs `"palace_bm25_offline"`).

### 2.3 Memoria (`matrixorigin/memoria`, v0.5.3)
- **Inspected Source:** `https://github.com/matrixorigin/memoria` (`memoria/Cargo.toml`, `memoria-api/src/lib.rs`, `models.rs`, `auth.rs`, `routes/memory.rs`, `routes/snapshots.rs`, `memoria-mcp/src/`)
- **Integration Finding:** Upstream Memoria is a workspace of server/CLI crates (`memoria-api`, `memoria-mcp`, `memoria-service`, `memoria-git`, `memoria-storage`) backed by MatrixOne (MySQL protocol with a vendored `sqlx-mysql` patch). It is **not** published on crates.io as an embeddable Rust crate.
- **Legitimate Integration Boundaries:**
  1. **REST API (`memoria serve` / Remote Memoria Cloud):**
     - Auth: `Authorization: Bearer <api_key_or_master_key>` and persona isolation header `X-User-Id: persona_<uuid>` (never using the reserved `grp_` prefix).
     - Health: `GET /health`, `GET /health/instance`.
     - Memory operations: `POST /v1/memories`, `POST /v1/memories/idempotent`, `POST /v1/memories/batch`, `GET /v1/memories`, `POST /v1/memories/retrieve`, `POST /v1/memories/search`, `POST /v1/memories/query`, `POST /v1/memories/fulltext-search`, `GET /v1/memories/:id`, `GET /v1/memories/:id/history`, `PUT /v1/memories/:id/correct`, `DELETE /v1/memories/:id`.
     - Version control: `POST/GET /v1/snapshots`, `GET/DELETE /v1/snapshots/:name`, `GET /v1/snapshots/:name/diff`, `POST /v1/snapshots/:name/rollback`, `POST/GET /v1/branches`, `DELETE /v1/branches/:name`, `POST /v1/branches/:name/checkout`, `GET /v1/branches/:name/diff`, `POST /v1/branches/:name/merge`, `POST /v1/branches/:name/apply`.
     - Governance: `POST /v1/governance`, `POST /v1/consolidate`, `POST /v1/reflect`.
  2. **MCP Interface:** Streamable HTTP (`POST /mcp`) or stdio subprocess (`memoria mcp`) using JSON-RPC 2.0 tools (`memory_store`, `memory_search`, `memory_snapshot`, `memory_rollback`, `memory_branch`, `memory_branches`, `memory_checkout`, `memory_merge`, `memory_diff`).
- **Deployment Modes Supported:** `Remote`, `SelfHosted` (including provided `docker-compose.memoria.yml` + MatrixOne), and `McpSubprocess`. When Memoria is unreachable, Bhava continues operating unimpeded and writes queue in SQLite `pending_sync_ops`.

### 2.4 NVIDIA Parakeet STT (`parakeet-rs = "=0.3.3"`)
- **Inspected Source:** `~/.cargo/registry/cache/.../parakeet-rs-0.3.3.crate`
- **`ort` Version Unification Finding:** `parakeet-rs 0.5.0` pins `ort = "=2.0.0-rc.15"`, which cannot unify with `palace-rs 0.20.16` (`ort = "=2.0.0-rc.11"`). `parakeet-rs = "=0.3.3"` uses `ort = "^2.0.0-rc.11"` and `ndarray = "^0.17"`, unifying seamlessly with both `palace-rs` and `kokoro-micro`.
- **Verified Public API:** `Parakeet::from_pretrained`, `ParakeetTDT::from_pretrained`, `ParakeetEOU::from_pretrained`, `Transcriber::transcribe_samples(audio: Vec<f32>, sample_rate: u32, channels: u16, mode: Option<TimestampMode>)`, `Transcriber::transcribe_file`.
- **Model Asset Finding on Host:** `~/.cache/huggingface/hub/models--nvidia--parakeet-tdt-0.6b-v3` currently contains `parakeet-tdt-0.6b-v3.nemo` (NeMo archive, not exported `.onnx` encoder/decoder/joiner files). `scripts/download_audio_models.sh` is provided to fetch/export ONNX assets (`encoder-model.onnx`, `decoder_joint-model.onnx`, `vocab.txt` or `model.onnx` + `model.onnx_data`). Until ONNX files are placed in the configured Parakeet model directory, STT reports `ModelNotLoaded` honestly and never fabricates transcripts.

### 2.5 Kokoro TTS (`kokoro-micro = "1.3.0"`)
- **Inspected Source:** `~/.cargo/registry/cache/.../kokoro-micro-1.3.0.crate`
- **Compatibility:** Pins `ort = "2.0.0-rc.11"` and `ndarray = "0.17.2"`, unifying cleanly with `palace-rs` and `parakeet-rs`.
- **Verified Public API:** `TtsEngine::new()`, `TtsEngine::with_paths(model_path, voices_path)`, `voices() -> Vec<String>`, `synthesize_with_options(text, voice, speed, gain, lang) -> Result<Vec<f32>, String>`, `phonemize`, `save_wav` (24 kHz mono `f32`).
- **Built-in G2P:** Built-in grapheme-to-phoneme front end for 9 languages (English, Mandarin, Japanese, etc.) with no C library build dependency (`espeak-ng` binary also installed on host).
- **Model Asset Finding on Host:** `~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M` contains PyTorch `kokoro-v1_0.pth`. `kokoro-micro` supports both local ONNX/NPZ paths (`kokoro-v1.0.onnx` / `voices.bin`) and auto-download (`0.onnx` / `0.bin`) on demand.

### 2.6 Linux Desktop Audio & GUI Constraints
- **Audio Hardware I/O:** `/usr/include/alsa/asoundlib.h` (`alsa-lib-devel`) is not installed on this Fedora 44 system, whereas PipeWire + PulseAudio CLI tools (`/usr/bin/pactl`, `/usr/bin/parec`, `/usr/bin/paplay`, `/usr/bin/pw-record`, `/usr/bin/pw-play`) are installed. We use `pactl` for real device discovery and `parec`/`paplay` raw `float32le` subprocess streams for real-time low-latency capture and playback without C header compilation failures.
- **Desktop GUI (`eframe 0.35` + `egui 0.35` + `egui_plot 0.36`):** Wayland, X11, EGL, OpenGL, and Vulkan system development packages are all verified present via `pkg-config`. (`eframe 0.38`/`egui_plot 0.39` require `rustc 1.95`, so `0.35.0`/`0.36.0` are pinned for `rustc 1.94.1`.)
