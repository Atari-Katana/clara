# Persona State Inspector (`docs/PERSONA_STATE_INSPECTOR.md`)

## 1. Purpose
The Persona State Inspector is a permanent first-class pane in the main navigation rail (`ui/state_inspector/mod.rs`). Every number, chart, timeline item, and health badge is populated from real backend state (`BhavaAuthority`, `PalaceExperienceStore`, `MemoriaHistoryStore`, `PersonaStateRepository`). **Zero fabricated metrics or decorative charts.**

## 2. Inspector Sections (A–G)
- **A. Identity:** Name, immutable UUID, avatar, description, active/inactive badge, creation timestamp, last activation timestamp, `config_version`.
- **B. Enduring Personality:** All 15 Bhava `TraitKind`s grouped by `TraitGroup` (`Communication`, `Emotional`, `Cognitive`, `Professional`), `Archetype`, original baseline trait levels vs current trait levels, and historical trait deltas from Memoria (distinct from temporary mood).
- **C. Current Emotional Condition:**
  - Tagged explicitly `[Source: Bhava Canonical]`: current `MoodState` label, 6-axis `MoodVector` (`joy`, `arousal`, `dominance`, `trust`, `interest`, `frustration`), Euclidean `intensity()`, `baseline` vector, `ActionTendency`, and `last_updated`.
  - Tagged explicitly `[Source: Memoria History]` (and local audit pending sync when Memoria is offline): historical emotional trajectory chart with selectable ranges (`CurrentSession`, `Last24Hours`, `Last7Days`, `Last30Days`, `AllHistory`). When history is empty or Memoria is offline, the UI states that honestly.
  - Plots rendered with `egui_plot`: (1) Current emotional vector bar chart, (2) Historical trajectory line chart, (3) Baseline vs Current comparison chart, (4) Recent transitions table.
  - **Validated Adjustment Workflow:** Users cannot drag raw numbers to overwrite canonical state. Instead, an "Appraise Emotional Adjustment" panel submits a structured `EmotionalEventProposal` with a mandatory reason through `PersonaContinuityOrchestrator::process_emotional_event()` -> Bhava computes the resulting state.
- **D. Relationship Development:** Live Bhava `affinity`, `trust`, `rel_type`, and `interaction_count` vs baseline, paired with Memoria relationship milestones and trajectory plot.
- **E. Significant Experiences:** Chronological timeline (`title`, `occurred_at`, `category`, `description`, `emotional_relevance`, `palace_ref`, `memoria_ref`, `provenance`). Clicking an entry queries Palace (`get_drawer_by_id`) and Memoria to display the verbatim original source record.
- **F. Memory Activity:** Live table of `memory_activity_log` entries (Palace/Memoria retrievals, writes, Bhava persistence, snapshots, governance, failures) with source references and status.
- **G. State Integrity:** Verified health status for Bhava, Palace, and Memoria (`last_verified_at`, active namespaces, pending outbox count, latest snapshot). Never reports healthy unless an actual probe or operation succeeded.

## 3. Real-Time Updates & Actions
- Subscribes to `AppEventBus` and triggers targeted refresh + `egui::Context::request_repaint()` on `PersonaActivated`, `EmotionalStateChanged`, `PersonalityChanged`, `RelationshipChanged`, `ExperienceRecorded`, `MemoryPersisted`, `MemoriaSnapshotCreated`, `SynchronizationFailed`, `SynchronizationRecovered`.
- Action bar: Persona selector, Manual Refresh, Create Snapshot, Inspect/Compare Snapshots, Validated Rollback, Sync Outbox Now, Export State Report (JSON & Markdown).
