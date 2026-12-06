# Clara GPUI Desktop (`clara-gui`)

Native Rust desktop application built on Zed's GPU-accelerated [`gpui`](https://gpui.rs) (`0.2.2`) framework and wired directly to `clara-soul` (`SoulCoordinator`, SQLite `SoulStore`, `SharedInferenceScheduler`, `DreadnoughtInferenceBackend`, `OpenAiCompatibleSseBackend`, `LibraryDaemon`, `HybridRetriever`, `RetentionGovernor`, `BeaconStore`, `PersonaManager`, and `DiagnosticsReport`).

## Running

```bash
./launch.sh gui
# Or directly with explicit options:
cargo run --release -p clara-gui -- --db-path ~/.local/share/clara/clara_soul.db
```

## CLI Flags & Environment Overrides

- `--config-dir <dir>`: Configuration directory containing `personality.toml` / `clara-soul.toml` (defaults to `config`).
- `--db-path <file>`: SQLite state database path (defaults to `$XDG_DATA_HOME/clara/clara_soul.db` or `~/.local/share/clara/clara_soul.db`).
- `--library-dir <dir>` / `CLARA_LIBRARY_DIR`: Document library folder indexed by the library scanner/daemon.
- `--llm-dir <dir>` / `CLARA_LLM_DIR`: Local Hugging Face safetensors directory for `DreadnoughtInferenceBackend`.
- `--draft-dir <dir>` / `CLARA_DRAFT_MODEL_DIR`: Optional paired EAGLE-3 draft weights directory.
- `--base-url <url>` / `CLARA_BASE_URL`: OpenAI-compatible or Ollama HTTP SSE endpoint.
- `--model <name>` / `CLARA_MODEL`: Model identifier for remote SSE endpoints.
- `--max-tokens <n>`: Maximum generated output tokens per turn.
- `--profile-out <dir>` / `CLARA_PROFILE_DIR`: Enable opt-in Chrome Trace (`trace.json`) and hotspot (`summary.json`) capture on exit.

## Keyboard Shortcuts

- `Enter`: Submit chat message or memory search (in focused input fields)
- `Ctrl+A/C/V/X` (and `Cmd+A/C/V/X`): Select all, copy, paste, cut inside text inputs
- `Ctrl+N` / `Cmd+N`: Create and switch to a new session
- `Ctrl+Q` / `Cmd+Q`: Quit Clara Desktop
