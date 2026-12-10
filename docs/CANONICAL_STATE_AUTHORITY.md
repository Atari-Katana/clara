# Canonical State Authority (`docs/CANONICAL_STATE_AUTHORITY.md`)

## 1. Core Invariant
**Bhava is the sole canonical authority for a persona's present personality profile, emotional state, mood vectors, and live relationship metrics.**
- Neither Palace nor Memoria may calculate or silently overwrite Bhava state.
- The internal `AppEventBus` transports notifications only; it never stores or arbitrates canonical state.
- The LLM may propose an emotional interpretation (or Bhava sentiment analysis may extract one), but all proposals MUST pass validation and be computed by Bhava.

## 2. Emotional Event Validation Pipeline
1. **Input / Proposal:** Text sentiment (`bhava::sentiment::analyze_sentences`) and/or structured LLM proposal `{ desirability, praiseworthiness, likelihood, caused_by_user, affinity_delta, trust_delta, classification, reason, confidence }`.
2. **Validation (`EmotionalEventInterpreter::validate`):**
   - Rejects `NaN` / `Inf` floats.
   - Clamps `desirability` to `-1.0..=1.0`, `praiseworthiness` to `-1.0..=1.0`, `likelihood` to `0.0..=1.0`, `affinity_delta` to `-0.25..=0.25`, `trust_delta` to `-0.20..=0.20` (preventing single-turn LLM hijacking).
   - Caps confidence to `0.0..=1.0` and scales by persona `mood_sensitivity`.
   - Rejects empty classifications or disallowed direct-state overrides.
3. **Bhava Computation (`BhavaAuthority::process_validated_proposal`):**
   - Decays current `EmotionalState` for elapsed time toward baseline.
   - Constructs `bhava::appraisal::Appraisal` and computes `appraise(&appraisal, Some(relationship.affinity))`.
   - Applies result via `apply_appraisal(&mut state, &result)`.
   - Applies persona `RegulationStrategy` via `RegulatedMood`.
   - Records `MoodSnapshot` and updates `GrowthLedger` without directly overwriting traits.
   - Persists canonical state via `SqliteBhavaStore`.
4. **Historical Recording:**
   - Constructs `HistoricalEmotionalRecord` from Bhava's resulting state (with `prev_state_ref`, `bhava_version = "2.0.0"`, `palace_refs`, `provenance`, `confidence`).
   - Persists to `emotional_transition_audit` and enqueues/writes to Memoria.

## 3. Historical Retrieval & Validated Rollback
- **Read-only Historical Inspection:** Retrieving Memoria trajectories, snapshots, or diffs never calls `save_emotional_state` or mutates `BhavaAuthority`.
- **Explicit Validated Rollback (`validated_historical_rollback`):**
  - Requires explicit operator action and reason string.
  - Rolls back Memoria's versioned timeline (`POST /v1/snapshots/:name/rollback`).
  - Only if `restore_bhava_state == true` AND the target snapshot contains a valid serialized `PersonalityProfile` / `EmotionalState` verified by `ValidationRules` does `BhavaAuthority::apply_validated_historical_rollback()` restore it, recording a new auditable transition entry (`classification = "validated_historical_restoration"`) with provenance pointing to the Memoria snapshot.
