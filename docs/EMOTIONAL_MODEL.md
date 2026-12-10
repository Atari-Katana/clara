# Emotional & Personality Model — Bhava (`docs/EMOTIONAL_MODEL.md`)

## 1. Enduring Personality (`bhava::traits` + `bhava::archetype`)
Bhava models enduring personality across **15 `TraitKind` dimensions** in 4 `TraitGroup`s, each rated on `TraitLevel` (`Lowest`, `Low`, `Balanced`, `High`, `Highest`):
- **Communication:** `Formality`, `Humor`, `Verbosity`, `Directness`
- **Emotional:** `Warmth`, `Empathy`, `Patience`
- **Cognitive:** `Confidence`, `Creativity`, `RiskTolerance`, `Curiosity`, `Skepticism`
- **Professional:** `Autonomy`, `Pedagogy`, `Precision`

Additional enduring identity structures:
- `PersonalityProfile`: generates behavioral instructions (`compose_prompt()`, `behavioral_instructions()`), group averages, and compatibility metrics.
- `IdentityContent`: 5-layer archetype representation (`Soul`, `Spirit`, `Brain`, `Body`, `Heart`) validated via `ValidationRules` and rendered via `compose_identity_prompt()`.
- `GrowthLedger`: accumulates trait pressure from sustained emotional appraisals (`apply_emotion`, `apply_pressure`, `decay`, `apply_growth`). Temporary emotional spikes do **not** arbitrarily rewrite traits; only sustained threshold-crossing pressure shifts a trait level by one step, and every such shift is recorded in Memoria.

## 2. Present Emotional Condition (`bhava::mood`)
Bhava tracks a 6-dimensional `MoodVector` (each dimension clamped to `-1.0..=1.0`, mapping cleanly to Pleasure-Arousal-Dominance plus interpersonal/epistemic affect):
- `joy` (Pleasure / Valence)
- `arousal` (Activation / Energy)
- `dominance` (Agency / Control)
- `trust` (Interpersonal openness)
- `interest` (Engagement / Curiosity)
- `frustration` (Irritation / Resistance)

`EmotionalState` holds:
- `mood: MoodVector` (current canonical vector)
- `baseline: MoodVector` (derived or configured equilibrium)
- `decay_half_life_secs: f64` (exponential half-life recovery toward baseline)
- `last_updated: DateTime<Utc>`
- `active_causes: Vec<ActiveCause>` (suppresses decay for sustained causes)

Bhava derives `MoodState` (e.g., `Content`, `Elated`, `Calm`, `Neutral`, `Anxious`, `Irritated`, `Frustrated`, `Melancholic`, `Curious`, `Trusting`, etc.), Euclidean `intensity()`, and `ActionTendency` (`action_tendency(&state.mood)`).

## 3. Appraisal, Triggers, Regulation & Decay
1. **Decay Toward Baseline:** On persona activation and before each turn, elapsed seconds since `last_updated` drive Bhava's decay calculation toward `baseline` scaled by `decay_half_life_secs`.
2. **Event Appraisal:** Conversational events are evaluated via `bhava::sentiment::analyze_sentences` and validated proposals into `bhava::appraisal::Appraisal` (`desirability`, `praiseworthiness`, `likelihood`, `caused_by`), then processed by `bhava::appraisal::appraise(&appraisal, affinity)` and `apply_appraisal(&mut state, &result)`.
3. **Emotion Regulation:** `bhava::regulation::RegulatedMood` applies the persona's configured `RegulationStrategy` (`Suppress`, `Reappraise`, `Distract`, etc.) at its configured effectiveness, preserving internal vs expressed gap metrics.
4. **Relationship Dynamics:** `bhava::relationship::Relationship` tracks `affinity` (`-1.0..=1.0`), `trust` (`0.0..=1.0`), `interaction_count`, `rel_type`, and decay toward neutral.

## 4. Behavioral Conditioning for LLM Generation
`BhavaAdapter::generate_conditioning_prompt()` combines:
- `PersonalityProfile::compose_prompt()` (trait spectrum instructions)
- `IdentityContent` (`compose_identity_prompt`)
- `compose_mood_prompt(&emotional_state)` + `mood_tone_guide(state.state())` + `action_tendency`
- Explicit numeric summary of current `MoodVector`, intensity, baseline deviation, and `Relationship` affinity/trust.
This ensures a reserved persona stays reserved even when `joy` is elevated, and a recovering persona visibly trends back toward baseline.
