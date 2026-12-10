use crate::core::persona::Persona;
use crate::personality::bhava::event_interpreter::ValidatedEmotionalProposal;
use crate::personality::bhava::state_authority::{
    BhavaAuthority, BhavaAuthorityError, CanonicalBhavaSnapshot, EmotionalTransitionOutput,
    TraitShiftEvent,
};
use crate::personality::bhava::state_persistence::SqliteBhavaStore;
use bhava::appraisal::{apply_appraisal, appraise, Appraisal};
use bhava::archetype::{compose_identity_prompt, CosmicArchetype, IdentityContent};
use bhava::growth::GrowthLedger;
use bhava::mood::{
    action_tendency, compose_mood_prompt, mood_tone_guide, EmotionalState, MoodHistory,
    MoodVector,
};
use bhava::regulation::RegulatedMood;
use bhava::relationship::{Relationship, RelationshipGraph, RelationshipType};
use bhava::store::BhavaStore;
use bhava::traits::{PersonalityProfile, TraitKind};
use chrono::Utc;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use uuid::Uuid;

pub const BHAVA_CRATE_VERSION: &str = "2.0.0";

struct InMemoryPersonaBhava {
    baseline_profile: PersonalityProfile,
    current_profile: PersonalityProfile,
    archetype: CosmicArchetype,
    identity: IdentityContent,
    emotional_state: EmotionalState,
    mood_history: MoodHistory,
    relationships: RelationshipGraph,
    growth_ledger: GrowthLedger,
}

pub struct BhavaAdapter {
    store: Arc<SqliteBhavaStore>,
    cache: Mutex<HashMap<Uuid, InMemoryPersonaBhava>>,
}

impl BhavaAdapter {
    pub fn new(store: Arc<SqliteBhavaStore>) -> Self {
        Self {
            store,
            cache: Mutex::new(HashMap::new()),
        }
    }

    fn build_initial_state(persona: &Persona) -> InMemoryPersonaBhava {
        let mut emotional_state = EmotionalState::with_baseline(persona.emotional_config.baseline.clone());
        emotional_state.mood = persona.emotional_config.initial_mood.clone();
        let _ = emotional_state.set_decay_half_life(persona.emotional_config.decay_half_life_secs);
        emotional_state.last_updated = Utc::now();

        let mut mood_history = MoodHistory::new(256);
        mood_history.record(emotional_state.snapshot());

        let mut rel = Relationship::new(
            persona.id.to_string(),
            persona.relationship_config.target_id.clone(),
        );
        rel.rel_type = persona.relationship_config.initial_type;
        rel.affinity = persona.relationship_config.baseline_affinity.clamp(-1.0, 1.0);
        rel.trust = persona.relationship_config.baseline_trust.clamp(0.0, 1.0);
        rel.decay_rate = persona.relationship_config.decay_rate.clamp(0.0, 1.0);

        let mut relationships = RelationshipGraph::new();
        relationships.upsert(rel);

        InMemoryPersonaBhava {
            baseline_profile: persona.bhava_config.profile.clone(),
            current_profile: persona.bhava_config.profile.clone(),
            archetype: persona.bhava_config.archetype,
            identity: persona.bhava_config.identity.clone(),
            emotional_state,
            mood_history,
            relationships,
            growth_ledger: GrowthLedger::new(),
        }
    }

    fn persist_all(&self, id_str: &str, st: &InMemoryPersonaBhava) -> Result<(), BhavaAuthorityError> {
        self.store
            .save_profile_with_baseline(
                id_str,
                &st.baseline_profile,
                &st.current_profile,
                st.archetype,
                &st.identity,
            )
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        self.store
            .save_emotional_state(id_str, &st.emotional_state)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        self.store
            .save_mood_history(id_str, &st.mood_history)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        self.store
            .save_relationships(id_str, &st.relationships)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        self.store
            .save_growth_ledger(id_str, &st.growth_ledger)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_or_init_locked(
        &self,
        cache: &mut HashMap<Uuid, InMemoryPersonaBhava>,
        persona: &Persona,
    ) -> Result<(), BhavaAuthorityError> {
        if cache.contains_key(&persona.id) {
            return Ok(());
        }
        let id_str = persona.id.to_string();
        if let Some(current_profile) = self.store.load_profile(&id_str) {
            let baseline_profile = self
                .store
                .load_baseline_profile(&id_str)
                .unwrap_or_else(|| persona.bhava_config.profile.clone());
            let (archetype, identity) = self
                .store
                .load_archetype_and_identity(&id_str)
                .unwrap_or((persona.bhava_config.archetype, persona.bhava_config.identity.clone()));
            let mut emotional_state = self
                .store
                .load_emotional_state(&id_str)
                .unwrap_or_else(|| EmotionalState::with_baseline(persona.emotional_config.baseline.clone()));
            // Apply elapsed decay upon restore from disk.
            emotional_state.apply_decay(Utc::now());
            let mood_history = self
                .store
                .load_mood_history(&id_str)
                .unwrap_or_else(|| MoodHistory::new(256));
            let relationships = self
                .store
                .load_relationships(&id_str)
                .unwrap_or_else(|| Self::build_initial_state(persona).relationships);
            let growth_ledger = self
                .store
                .load_growth_ledger(&id_str)
                .unwrap_or_default();

            let loaded = InMemoryPersonaBhava {
                baseline_profile,
                current_profile,
                archetype,
                identity,
                emotional_state,
                mood_history,
                relationships,
                growth_ledger,
            };
            self.persist_all(&id_str, &loaded)?;
            cache.insert(persona.id, loaded);
        } else {
            let initial = Self::build_initial_state(persona);
            self.persist_all(&id_str, &initial)?;
            self.store
                .append_snapshot(&id_str, &initial.emotional_state.snapshot())
                .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
            cache.insert(persona.id, initial);
        }
        Ok(())
    }

    fn build_snapshot(
        &self,
        persona: &Persona,
        st: &InMemoryPersonaBhava,
    ) -> CanonicalBhavaSnapshot {
        let id_str = persona.id.to_string();
        let rel = st
            .relationships
            .get(&id_str, &persona.relationship_config.target_id)
            .cloned()
            .unwrap_or_else(|| Relationship::new(&id_str, &persona.relationship_config.target_id));
        let recent_snapshots = self.store.load_snapshots(&id_str, 64);
        CanonicalBhavaSnapshot {
            persona_id: persona.id,
            baseline_profile: st.baseline_profile.clone(),
            current_profile: st.current_profile.clone(),
            archetype: st.archetype,
            identity: st.identity.clone(),
            emotional_state: st.emotional_state.clone(),
            mood_state: st.emotional_state.classify(),
            intensity: st.emotional_state.mood.intensity(),
            deviation_from_baseline: st.emotional_state.deviation(),
            action_tendency: format!("{:?}", action_tendency(&st.emotional_state.mood)),
            relationship: rel,
            growth_ledger: st.growth_ledger.clone(),
            recent_snapshots,
            bhava_version: BHAVA_CRATE_VERSION.to_string(),
            captured_at: Utc::now(),
        }
    }
}

impl BhavaAuthority for BhavaAdapter {
    fn initialize_persona(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        let initial = Self::build_initial_state(persona);
        let id_str = persona.id.to_string();
        self.persist_all(&id_str, &initial)?;
        self.store
            .append_snapshot(&id_str, &initial.emotional_state.snapshot())
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        let snap = self.build_snapshot(persona, &initial);
        cache.insert(persona.id, initial);
        Ok(snap)
    }

    fn load_or_restore_persona(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        Ok(self.build_snapshot(persona, st))
    }

    fn apply_time_decay(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        st.emotional_state.apply_decay(Utc::now());
        self.store
            .save_emotional_state(&persona.id.to_string(), &st.emotional_state)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        Ok(self.build_snapshot(persona, st))
    }

    fn process_validated_proposal(
        &self,
        persona: &Persona,
        proposal: &ValidatedEmotionalProposal,
    ) -> Result<EmotionalTransitionOutput, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;

        let id_str = persona.id.to_string();
        let prev_ref = format!(
            "{}:{}",
            st.emotional_state.classify(),
            st.emotional_state.last_updated.to_rfc3339()
        );

        // 1. Decay toward baseline before applying new stimulation
        st.emotional_state.apply_decay(Utc::now());

        // 2. Apply relationship interaction
        let target = &persona.relationship_config.target_id;
        st.relationships
            .record_interaction(&id_str, target, proposal.affinity_delta, proposal.trust_delta);
        let affinity_to_cause = st
            .relationships
            .get(&id_str, target)
            .map(|r| r.affinity);

        // 3. OCC Appraisal via Bhava
        let mut appraisal = Appraisal::event(&proposal.description, proposal.desirability)
            .with_praise(proposal.praiseworthiness)
            .with_likelihood(proposal.likelihood);
        if proposal.caused_by_user {
            appraisal = appraisal.caused_by(target.clone());
        } else {
            appraisal = appraisal.by_self();
        }

        let appraisal_result = appraise(&appraisal, affinity_to_cause);
        apply_appraisal(&mut st.emotional_state, &appraisal_result);

        // 4. Apply any validated keyword nudges through EmotionalState::stimulate
        for &(emotion, delta) in &proposal.keyword_nudges {
            st.emotional_state.stimulate(emotion, delta);
        }

        // 5. Apply configured Emotion Regulation strategy
        let mut regulated = RegulatedMood::from_state(&st.emotional_state);
        regulated.regulate(
            persona.emotional_config.regulation_strategy.clone(),
            persona.emotional_config.regulation_effectiveness,
        );
        let suppression_gap = regulated.suppression_gap();
        st.emotional_state.mood = regulated.felt;

        // 6. Snapshot and record in MoodHistory + SQLite
        let snap = st.emotional_state.snapshot();
        st.mood_history.record(snap.clone());
        self.store
            .append_snapshot(&id_str, &snap)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;

        // 7. Experience-driven personality pressure (enduring; only shifts on sustained threshold)
        let before_levels: Vec<(TraitKind, bhava::traits::TraitLevel)> = TraitKind::ALL
            .iter()
            .map(|&k| (k, st.current_profile.get_trait(k)))
            .collect();
        for &(appraised_emo, intensity) in &appraisal_result.emotions {
            st.growth_ledger.apply_emotion(appraised_emo, intensity);
        }
        let mut trait_shifts = Vec::new();
        if st.growth_ledger.apply_growth(&mut st.current_profile) > 0 {
            for (k, old_lvl) in before_levels {
                let new_lvl = st.current_profile.get_trait(k);
                if new_lvl != old_lvl {
                    trait_shifts.push(TraitShiftEvent {
                        trait_kind: k,
                        previous_level: old_lvl,
                        new_level: new_lvl,
                    });
                }
            }
        }
        st.growth_ledger.decay();

        self.persist_all(&id_str, st)?;

        let resulting_rel = st
            .relationships
            .get(&id_str, target)
            .cloned()
            .unwrap_or_else(|| Relationship::new(&id_str, target));

        Ok(EmotionalTransitionOutput {
            previous_state_ref: prev_ref,
            resulting_state: st.emotional_state.clone(),
            mood_label: st.emotional_state.classify(),
            intensity: st.emotional_state.mood.intensity(),
            expressed_mood: regulated.expressed,
            suppression_gap,
            resulting_relationship: resulting_rel,
            trait_shifts,
            bhava_version: BHAVA_CRATE_VERSION.to_string(),
        })
    }

    fn update_relationship(
        &self,
        persona: &Persona,
        affinity_delta: f32,
        trust_delta: f32,
        rel_type: Option<RelationshipType>,
    ) -> Result<Relationship, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        let id_str = persona.id.to_string();
        let target = &persona.relationship_config.target_id;
        st.relationships
            .record_interaction(&id_str, target, affinity_delta.clamp(-1.0, 1.0), trust_delta.clamp(-1.0, 1.0));
        if let (Some(rt), Some(rel)) = (rel_type, st.relationships.get_mut(&id_str, target)) {
            rel.rel_type = rt;
        }
        self.store
            .save_relationships(&id_str, &st.relationships)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        Ok(st
            .relationships
            .get(&id_str, target)
            .cloned()
            .unwrap_or_else(|| Relationship::new(&id_str, target)))
    }

    fn update_personality_profile(
        &self,
        persona: &Persona,
        new_profile: PersonalityProfile,
        archetype: CosmicArchetype,
        identity: IdentityContent,
    ) -> Result<Vec<TraitShiftEvent>, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        let mut shifts = Vec::new();
        for &kind in TraitKind::ALL {
            let old = st.current_profile.get_trait(kind);
            let new = new_profile.get_trait(kind);
            if old != new {
                shifts.push(TraitShiftEvent {
                    trait_kind: kind,
                    previous_level: old,
                    new_level: new,
                });
            }
        }
        st.current_profile = new_profile;
        st.archetype = archetype;
        st.identity = identity;
        // Also update baseline decay half-life and baseline mood vector from persona config
        let _ = st
            .emotional_state
            .set_decay_half_life(persona.emotional_config.decay_half_life_secs);
        st.emotional_state.baseline = persona.emotional_config.baseline.clone();

        self.persist_all(&persona.id.to_string(), st)?;
        Ok(shifts)
    }

    fn apply_validated_historical_rollback(
        &self,
        persona: &Persona,
        restored_state: EmotionalState,
        restored_profile: Option<PersonalityProfile>,
        reason: &str,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError> {
        if reason.trim().is_empty() {
            return Err(BhavaAuthorityError::InvalidRollback(
                "explicit reason is required for validated Bhava historical restoration".into(),
            ));
        }
        // Validate mood dimensions are finite and bounded
        for (_, v) in restored_state.mood.iter() {
            if !v.is_finite() || !(-1.0..=1.0).contains(&v) {
                return Err(BhavaAuthorityError::InvalidRollback(
                    "restored mood vector contains invalid values".into(),
                ));
            }
        }
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        st.emotional_state = restored_state;
        st.emotional_state.last_updated = Utc::now();
        if let Some(profile) = restored_profile {
            st.current_profile = profile;
        }
        let snap = st.emotional_state.snapshot();
        st.mood_history.record(snap.clone());
        let id_str = persona.id.to_string();
        self.persist_all(&id_str, st)?;
        self.store
            .append_snapshot(&id_str, &snap)
            .map_err(|e| BhavaAuthorityError::Storage(e.to_string()))?;
        Ok(self.build_snapshot(persona, st))
    }

    fn generate_conditioning_prompt(
        &self,
        persona: &Persona,
    ) -> Result<String, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get_mut(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        st.emotional_state.apply_decay(Utc::now());

        let mut regulated = RegulatedMood::from_state(&st.emotional_state);
        regulated.regulate(
            persona.emotional_config.regulation_strategy.clone(),
            persona.emotional_config.regulation_effectiveness,
        );

        let mut temp_expressed_state = st.emotional_state.clone();
        temp_expressed_state.mood = regulated.expressed.clone();

        let trait_prompt = st.current_profile.compose_prompt();
        let identity_prompt = compose_identity_prompt(&st.identity);
        let mood_prompt = compose_mood_prompt(&temp_expressed_state);
        let mood_label = st.emotional_state.classify();
        let tendency = action_tendency(&regulated.expressed);
        let guide = mood_tone_guide(mood_label);

        let rel = st
            .relationships
            .get(&persona.id.to_string(), &persona.relationship_config.target_id)
            .cloned()
            .unwrap_or_else(|| {
                Relationship::new(
                    persona.id.to_string(),
                    persona.relationship_config.target_id.clone(),
                )
            });

        let m = &st.emotional_state.mood;
        let b = &st.emotional_state.baseline;
        Ok(format!(
            "Archetype: {}\n{}\n{}\n{}\nBehavioral Tone: {}\nAction Tendency: {:?}\n\
             Canonical Mood Vector (Joy={:.2}, Arousal={:.2}, Dominance={:.2}, Trust={:.2}, Interest={:.2}, Frustration={:.2}; Intensity={:.2})\n\
             Emotional Baseline (Joy={:.2}, Arousal={:.2}, Dominance={:.2}, Trust={:.2}, Interest={:.2}, Frustration={:.2})\n\
             Relationship State (Type={}, Affinity={:.2}, Trust={:.2}, Interactions={})\n\
             Conditioning Rule: Express your current mood strictly through the lens of your enduring personality traits above.",
            st.archetype,
            identity_prompt.trim(),
            trait_prompt.trim(),
            mood_prompt.trim(),
            guide,
            tendency,
            m.joy, m.arousal, m.dominance, m.trust, m.interest, m.frustration,
            m.intensity(),
            b.joy, b.arousal, b.dominance, b.trust, b.interest, b.frustration,
            rel.rel_type, rel.affinity, rel.trust, rel.interaction_count,
        ))
    }

    fn canonical_snapshot(
        &self,
        persona: &Persona,
    ) -> Result<CanonicalBhavaSnapshot, BhavaAuthorityError> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        self.load_or_init_locked(&mut cache, persona)?;
        let st = cache
            .get(&persona.id)
            .ok_or(BhavaAuthorityError::NotInitialized(persona.id))?;
        Ok(self.build_snapshot(persona, st))
    }

    fn flush_persistence(&self, persona_id: Uuid) -> Result<(), BhavaAuthorityError> {
        let cache = self
            .cache
            .lock()
            .map_err(|_| BhavaAuthorityError::Storage("cache lock poisoned".into()))?;
        if let Some(st) = cache.get(&persona_id) {
            self.persist_all(&persona_id.to_string(), st)?;
        }
        Ok(())
    }
}

/// Helper to construct a `MoodVector` from explicit dimensions.
pub fn make_mood_vector(
    joy: f32,
    arousal: f32,
    dominance: f32,
    trust: f32,
    interest: f32,
    frustration: f32,
) -> MoodVector {
    MoodVector {
        joy: joy.clamp(-1.0, 1.0),
        arousal: arousal.clamp(-1.0, 1.0),
        dominance: dominance.clamp(-1.0, 1.0),
        trust: trust.clamp(-1.0, 1.0),
        interest: interest.clamp(-1.0, 1.0),
        frustration: frustration.clamp(-1.0, 1.0),
    }
}
