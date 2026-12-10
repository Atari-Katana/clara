# Memory Consistency, Events, and Recovery (`docs/MEMORY_CONSISTENCY.md`)

## 1. Typed Internal Event Bus (`AppEventBus`)
Every state-changing operation emits an `AppEventEnvelope`:
```rust
pub struct AppEventEnvelope {
    pub event_id: Uuid,
    pub persona_id: Option<Uuid>,
    pub timestamp: DateTime<Utc>,
    pub session_id: Option<String>,
    pub source: SubsystemSource,
    pub correlation_id: Uuid,
    pub kind: AppEventKind,
}
```
Mandatory `AppEventKind` variants:
1. `PersonaActivated`
2. `PersonaDeactivated`
3. `ConversationStarted`
4. `ConversationCompleted`
5. `ExperienceRecorded`
6. `EmotionalStateChanged`
7. `PersonalityChanged`
8. `RelationshipChanged`
9. `MemoryPersisted`
10. `MemoriaSnapshotCreated`
11. `SynchronizationFailed`
12. `SynchronizationRecovered`

**Invariant:** The event bus is strictly a broadcast notification transport (`tokio::sync::broadcast`). No component reconstructs canonical state by folding bus messages.

## 2. Transactional Outbox & Idempotency
1. **Local Commit First:** `PersonaStateRepository` commits `emotional_transition_audit` / `local_experience_index` AND inserts a row into `pending_sync_ops` inside a single SQLite transaction (`BEGIN IMMEDIATE ... COMMIT`).
2. **Idempotency Keys:** Every outbox record carries a unique `idempotency_key`. Completed keys are stored in `idempotency_receipts` locally and sent as `idempotency_key` to Memoria `/v1/memories/idempotent` (and checked against `drawer_id` in Palace).
3. **Immediate Delivery Attempt:** The orchestrator immediately attempts delivery. On verified success (`2xx` + receipt), it marks the outbox op `completed` and records `idempotency_receipts`. On failure, it sets `status = 'retrying'`, increments `retry_count`, schedules `next_retry_at` with exponential backoff (`min(300s, 2^retry_count)`), and emits `SynchronizationFailed`.

## 3. Startup Reconciliation & Crash Recovery (`recover_incomplete_operations`)
On application boot:
1. Scan `conversations` for `status = 'active'` left open by a crash; transition them to `'interrupted'`, write a recovery diary note to Palace if messages exist, and verify Bhava persistence consistency.
2. Reset any `pending_sync_ops` stuck in `'in_flight'` back to `'retrying'`.
3. Trigger `synchronize_persona_history` for every persona with pending outbox operations.
4. Emit `SynchronizationRecovered` when previously failed operations succeed.
