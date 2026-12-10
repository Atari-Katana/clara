# Memory Orchestration — PersonaContinuityOrchestrator (`docs/MEMORY_ORCHESTRATION.md`)

## 1. Sole Coordination Layer
`PersonaContinuityOrchestrator` is the single application-facing coordinator bridging:
- `bhava: Arc<dyn BhavaAuthority>`
- `palace: Arc<dyn PalaceExperienceStore>`
- `memoria: Arc<dyn MemoriaHistoryStore>`
- `repo: Arc<dyn PersonaStateRepository>`
- `event_bus: AppEventBus`

No UI view, LLM provider, or persona editor communicates directly with Palace or Memoria.

## 2. Authoritative Routing Table
| Data Domain | Authoritative Owner | Secondary / Index |
|---|---|---|
| Current emotional state (`EmotionalState`, `MoodVector`) | **Bhava** (`SqliteBhavaStore`) | Transition audit in SQLite + historical log in Memoria |
| Enduring personality profile & traits | **Persona Config + Bhava** | Historical changes versioned in Memoria |
| Live relationship affinity/trust | **Bhava** (`RelationshipGraph`) | Milestones versioned in Memoria + Palace `relationships` |
| Verbatim conversations & originals | **Palace** (`palace.db` per persona) | Referenced by ID in SQLite `conversation_messages` |
| Autobiographical memories & diaries | **Palace** | Significant narrative summaries linked in Memoria |
| Emotional trajectory, snapshots, branches | **Memoria** | Local `emotional_transition_audit` + `pending_sync_ops` |
| Pending sync & crash recovery | **PersonaStateRepository** (SQLite) | — |

## 3. Unified Context Structure (`PersonaMemoryContext`)
Every turn constructs an isolated `PersonaMemoryContext`:
- `persona_id: Uuid`
- `conversation_id: Uuid`
- `session_id: String`
- `personality_profile: PersonalityProfile`
- `canonical_emotional_state: EmotionalState`
- `mood_state_label: String`, `emotional_intensity: f32`, `action_tendency: String`
- `emotional_trajectory: Vec<HistoricalEmotionalRecord>` (tagged `[Source: Memoria]` or `[Source: LocalAuditPendingSync]`)
- `relationship_state: Relationship`
- `relationship_history: Vec<MemoriaRecord>`
- `significant_experiences: Vec<ExperienceEntry>`
- `relevant_memories: Vec<PalaceRetrievalHit>`
- `recent_diary_entries: Vec<PalaceDiaryEntry>`
- `beliefs: Vec<String>`, `preferences: Vec<PalaceRetrievalHit>`
- `retrieval_provenance: Vec<RetrievalProvenanceEntry>`
- `context_timestamp: DateTime<Utc>`

## 4. Required 12 Orchestrator Operations
1. `activate_persona(persona_id)`: executes the 12-step activation sequence (config -> Bhava profile & canonical state + time decay -> Memoria trajectory/personality/relationship/experiences -> Palace memories/diaries -> resolve refs -> context -> `PersonaActivated` event).
2. `deactivate_persona(persona_id)`: executes the 9-step deactivation sequence (flush Bhava -> persist canonical state -> flush emotional transitions to Memoria -> write significant experiences -> write Palace session diary -> verify writes -> persist pending ops -> mark session `clean_closed` -> `PersonaDeactivated` event).
3. `build_conversation_context(persona_id, conversation_id, query)`: constructs persona-isolated `PersonaMemoryContext` with traceable provenance.
4. `record_conversation_experience(persona_id, session_id, turn_or_experience)`: stores verbatim in Palace, updates `local_experience_index`, and persists significant experience to Memoria (or durable outbox).
5. `process_emotional_event(persona_id, session_id, proposal, palace_refs)`: runs the 12-step emotional pipeline through Bhava, writes audit + Memoria transition, emits `EmotionalStateChanged`.
6. `record_personality_development(persona_id, event)`: applies validated growth/edit via Bhava, persists to Memoria, optionally creates milestone snapshot, emits `PersonalityChanged`.
7. `record_relationship_event(persona_id, session_id, event)`: updates Bhava `Relationship`, persists to Palace `relationships` and Memoria, emits `RelationshipChanged`.
8. `retrieve_persona_history(persona_id, range)`: fetches Memoria history + snapshot/branch metadata without mutating Bhava.
9. `create_persona_snapshot(persona_id, name, reason, automatic)`: creates Memoria snapshot and emits `MemoriaSnapshotCreated`.
10. `compare_persona_snapshots(persona_id, base, target)`: fetches diff/comparison from Memoria.
11. `recover_incomplete_operations()`: startup reconciliation of interrupted sessions, Bhava persistence check, and outbox replay.
12. `synchronize_persona_history(persona_id)`: drains `pending_sync_ops` with idempotency keys and backoff; emits `SynchronizationRecovered` or `SynchronizationFailed`.
