use crate::application::events::{AppEventBus, AppEventEnvelope, AppEventKind};
use crate::core::conversation::{Conversation, ConversationStatus};
use crate::core::persona::Persona;
use crate::core::state::{HealthStatus, SubsystemHealth, SubsystemKind};
use crate::memory::memoria::{
    HistoricalEmotionalRecord, MemoriaBranchInfo, MemoriaDiffResult, MemoriaHistoryStore,
    MemoriaSnapshotInfo, PersonalityDevelopmentRecord, RelationshipEventRecord,
    SignificantExperienceRecord, KIND_EMOTIONAL_TRANSITION, KIND_PERSONALITY_DEVELOPMENT,
    KIND_RELATIONSHIP_EVENT,
};
use crate::memory::palace::{PalaceError, PalaceExperienceStore, PalaceRetrievalHit};
use crate::memory::persona::{
    PersonaMemoryNamespace, ROOM_EXPERIENCES, ROOM_PREFERENCES, ROOM_RELATIONSHIPS,
};
use crate::persistence::{
    EmotionalTransitionAuditRow, LocalExperienceRow, PendingSyncOp, PersonaDeletePolicy,
    PersonaStateRepository, SyncOpStatus,
};
use crate::personality::bhava::{
    BhavaAuthority, CanonicalBhavaSnapshot, EmotionalEventInterpreter, EmotionalEventProposal,
    EmotionalTransitionOutput, TraitShiftEvent,
};
use bhava::archetype::{CosmicArchetype, IdentityContent};
use bhava::mood::EmotionalState;
use bhava::relationship::RelationshipType;
use bhava::traits::PersonalityProfile;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use thiserror::Error;
use uuid::Uuid;

use super::memory_context::{
    trajectory_point_from_memoria, ExperienceDetailView, ExperienceTimelineItem, HistoryRange,
    PersonaHistoryReport, PersonaInspectorSnapshot, PersonaMemoryContext,
    RetrievalProvenanceEntry, SnapshotComparison, TrajectoryPoint,
};

#[derive(Debug, Error)]
pub enum OrchestratorError {
    #[error("persistence error: {0}")]
    Persistence(#[from] crate::persistence::repository::PersistenceError),
    #[error("bhava authority error: {0}")]
    Bhava(#[from] crate::personality::bhava::BhavaAuthorityError),
    #[error("emotional proposal validation failed: {0}")]
    ProposalValidation(#[from] crate::personality::bhava::ProposalValidationError),
    #[error("palace error: {0}")]
    Palace(#[from] PalaceError),
    #[error("memoria error: {0}")]
    Memoria(#[from] crate::memory::memoria::MemoriaError),
    #[error("persona not found: {0}")]
    PersonaNotFound(Uuid),
    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperienceInput {
    pub title: String,
    pub category: String,
    pub description: String,
    pub emotional_relevance: f32,
    pub room: Option<String>,
    pub source_file: Option<String>,
    pub significant_for_memoria: bool,
    pub kg_triple: Option<(String, String, String)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyncReport {
    pub attempted: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub remaining_pending: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub interrupted_conversations_recovered: usize,
    pub sync_report: SyncReport,
}

#[derive(Debug, Clone)]
pub struct ActiveSessionInfo {
    pub persona_id: Uuid,
    pub conversation_id: Uuid,
    pub session_id: String,
    pub started_at: DateTime<Utc>,
    pub turn_counter: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", content = "data")]
enum OutboxPayload {
    MemoriaEmotionalTransition {
        persona_ns: String,
        record: HistoricalEmotionalRecord,
    },
    MemoriaPersonalityDev {
        persona_ns: String,
        record: PersonalityDevelopmentRecord,
    },
    MemoriaRelationshipEvent {
        persona_ns: String,
        record: RelationshipEventRecord,
    },
    MemoriaSignificantExperience {
        persona_ns: String,
        record: SignificantExperienceRecord,
    },
    PalaceExperienceDrawer {
        persona_id: Uuid,
        palace_ns: String,
        memoria_ns: String,
        room: String,
        source_file: String,
        chunk_index: usize,
        content: String,
        importance: f64,
    },
    PalaceDiary {
        persona_id: Uuid,
        palace_ns: String,
        memoria_ns: String,
        session_id: String,
        topic: String,
        entry: String,
        timestamp: DateTime<Utc>,
    },
}

/// Central coordination service for identity, memory, emotional continuity, and
/// synchronization across Bhava, Palace-rs, and Memoria.
pub struct PersonaContinuityOrchestrator {
    bhava: Arc<dyn BhavaAuthority>,
    palace: Arc<dyn PalaceExperienceStore>,
    memoria: Arc<dyn MemoriaHistoryStore>,
    repo: Arc<dyn PersonaStateRepository>,
    event_bus: AppEventBus,
    palace_root: PathBuf,
    active_sessions: Mutex<HashMap<Uuid, ActiveSessionInfo>>,
}

impl PersonaContinuityOrchestrator {
    pub fn new(
        bhava: Arc<dyn BhavaAuthority>,
        palace: Arc<dyn PalaceExperienceStore>,
        memoria: Arc<dyn MemoriaHistoryStore>,
        repo: Arc<dyn PersonaStateRepository>,
        event_bus: AppEventBus,
        palace_root: PathBuf,
    ) -> Self {
        Self {
            bhava,
            palace,
            memoria,
            repo,
            event_bus,
            palace_root,
            active_sessions: Mutex::new(HashMap::new()),
        }
    }

    pub fn event_bus(&self) -> &AppEventBus {
        &self.event_bus
    }

    pub fn repository(&self) -> &Arc<dyn PersonaStateRepository> {
        &self.repo
    }

    pub fn bhava(&self) -> &Arc<dyn BhavaAuthority> {
        &self.bhava
    }

    pub fn palace(&self) -> &Arc<dyn PalaceExperienceStore> {
        &self.palace
    }

    pub fn memoria(&self) -> &Arc<dyn MemoriaHistoryStore> {
        &self.memoria
    }

    pub fn namespace_for(&self, persona: &Persona) -> PersonaMemoryNamespace {
        PersonaMemoryNamespace::for_persona(
            &self.palace_root,
            persona.id,
            &persona.palace_namespace,
            &persona.memoria_namespace,
        )
    }

    pub fn active_session(&self, persona_id: Uuid) -> Option<ActiveSessionInfo> {
        self.active_sessions
            .lock()
            .ok()
            .and_then(|m| m.get(&persona_id).cloned())
    }

    fn require_persona(&self, persona_id: Uuid) -> Result<Persona, OrchestratorError> {
        self.repo
            .get_persona(persona_id)?
            .ok_or(OrchestratorError::PersonaNotFound(persona_id))
    }

    /// Operation 1: Full 12-step persona activation sequence.
    pub async fn activate_persona(
        &self,
        persona_id: Uuid,
    ) -> Result<PersonaMemoryContext, OrchestratorError> {
        let corr = Uuid::new_v4();

        // 1. Load persona configuration
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);

        // If another persona has an active session, cleanly deactivate it first.
        if let Some(prev_active) = self.repo.get_active_persona()?
            && prev_active.id != persona_id {
                let _ = self.deactivate_persona(prev_active.id).await;
            }
        self.repo.set_active_persona(Some(persona_id))?;

        // 2 & 3. Load Bhava personality profile + restore canonical emotional state with decay
        let _bhava_snap = self.bhava.load_or_restore_persona(&persona)?;
        let _ = self.bhava.apply_time_decay(&persona)?;

        // Create active conversation session
        let conversation_id = Uuid::new_v4();
        let session_id = format!("sess_{}", conversation_id.simple());
        let now = Utc::now();
        let conv = Conversation {
            id: conversation_id,
            persona_id,
            session_id: session_id.clone(),
            title: format!("Session {}", now.format("%Y-%m-%d %H:%M UTC")),
            status: ConversationStatus::Active,
            started_at: now,
            ended_at: None,
        };
        self.repo.create_conversation(&conv)?;
        if let Ok(mut sessions) = self.active_sessions.lock() {
            sessions.insert(
                persona_id,
                ActiveSessionInfo {
                    persona_id,
                    conversation_id,
                    session_id: session_id.clone(),
                    started_at: now,
                    turn_counter: 0,
                },
            );
        }

        let _ = self.repo.log_activity(
            persona_id,
            "orchestrator",
            "activate_persona",
            &session_id,
            "ok",
            &format!("Activated persona '{}'", persona.display_name),
        );

        // 4..10. Retrieve Memoria + Palace history (non-mutating to Bhava!) and build context
        let ctx = self
            .build_conversation_context(persona_id, conversation_id, "activation_context")
            .await?;

        // 11 & 12. Emit activation + conversation started events (updates UI/Inspector)
        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id.clone()),
            SubsystemKind::Bhava,
            corr,
            AppEventKind::PersonaActivated {
                persona_name: persona.display_name.clone(),
            },
        ));
        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id),
            SubsystemKind::Repository,
            corr,
            AppEventKind::ConversationStarted { conversation_id },
        ));
        let _ = ns;
        Ok(ctx)
    }

    /// Operation 2: Full 9-step persona deactivation & clean session closure sequence.
    pub async fn deactivate_persona(&self, persona_id: Uuid) -> Result<(), OrchestratorError> {
        let corr = Uuid::new_v4();
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);

        // 1 & 2. Flush pending Bhava persistence operations and canonical state
        self.bhava.flush_persistence(persona_id)?;
        let bhava_snap = self.bhava.canonical_snapshot(&persona)?;

        let session_opt = self
            .active_sessions
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&persona_id));

        let session_id = session_opt
            .as_ref()
            .map(|s| s.session_id.clone())
            .unwrap_or_else(|| "no_active_session".to_string());

        // 3 & 4 & 5. Flush pending outbox synchronization to Memoria & Palace
        let _ = self.synchronize_persona_history(persona_id).await;

        // 6. Write a session diary to Palace (or queue to outbox if Palace is temporarily unavailable)
        let now = Utc::now();
        let turn_count = session_opt.as_ref().map(|s| s.turn_counter).unwrap_or(0);
        let diary_text = format!(
            "Session closed cleanly for {}. Turns recorded: {}. Canonical mood on close: {} (intensity {:.2}). Relationship affinity={:.2}, trust={:.2}.",
            persona.display_name,
            turn_count,
            bhava_snap.mood_state,
            bhava_snap.intensity,
            bhava_snap.relationship.affinity,
            bhava_snap.relationship.trust
        );
        match self
            .palace
            .write_session_diary(&ns, &session_id, "session_close", &diary_text, now)
            .await
        {
            Ok(drawer_id) => {
                let _ = self.repo.log_activity(
                    persona_id,
                    "palace",
                    "write_session_diary",
                    &drawer_id,
                    "ok",
                    "Session closing diary persisted",
                );
                self.event_bus.publish(AppEventEnvelope::new(
                    Some(persona_id),
                    Some(session_id.clone()),
                    SubsystemKind::Palace,
                    corr,
                    AppEventKind::MemoryPersisted {
                        subsystem: SubsystemKind::Palace,
                        reference_id: drawer_id,
                    },
                ));
            }
            Err(e) => {
                let key = format!("palace_diary:{persona_id}:{session_id}:{}", now.timestamp_millis());
                let payload = OutboxPayload::PalaceDiary {
                    persona_id,
                    palace_ns: persona.palace_namespace.clone(),
                    memoria_ns: persona.memoria_namespace.clone(),
                    session_id: session_id.clone(),
                    topic: "session_close".to_string(),
                    entry: diary_text,
                    timestamp: now,
                };
                self.enqueue_outbox_op(
                    persona_id,
                    "palace",
                    "write_session_diary",
                    &key,
                    &payload,
                    Some(&e.to_string()),
                )?;
            }
        }

        // 7 & 8 & 9. Mark active conversation cleanly completed & deactivate persona flag
        if let Some(sess) = session_opt {
            self.repo.update_conversation_status(
                sess.conversation_id,
                ConversationStatus::CleanClosed,
                Some(now),
            )?;
            self.event_bus.publish(AppEventEnvelope::new(
                Some(persona_id),
                Some(sess.session_id.clone()),
                SubsystemKind::Repository,
                corr,
                AppEventKind::ConversationCompleted {
                    conversation_id: sess.conversation_id,
                    clean: true,
                },
            ));
        }
        if self
            .repo
            .get_active_persona()?
            .is_some_and(|p| p.id == persona_id)
        {
            self.repo.set_active_persona(None)?;
        }

        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id),
            SubsystemKind::Bhava,
            corr,
            AppEventKind::PersonaDeactivated {
                persona_name: persona.display_name,
                clean_shutdown: true,
            },
        ));
        Ok(())
    }

    /// Operation 3: Builds an isolated, provenance-tracked `PersonaMemoryContext`.
    pub async fn build_conversation_context(
        &self,
        persona_id: Uuid,
        conversation_id: Uuid,
        user_query: &str,
    ) -> Result<PersonaMemoryContext, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let session_id = self
            .active_session(persona_id)
            .map(|s| s.session_id)
            .unwrap_or_else(|| format!("sess_{}", conversation_id.simple()));

        // Canonical Bhava state (always authoritative; apply decay first)
        let bhava_snap = self.bhava.apply_time_decay(&persona)?;
        let conditioning = self.bhava.generate_conditioning_prompt(&persona)?;

        // Retrieve Palace memories (strictly persona-isolated unless shared policy enabled)
        let mut provenance = Vec::new();
        let (relevant_memories, palace_available) = match self
            .palace
            .retrieve_memories(
                &ns,
                user_query,
                None,
                persona.memory_policy.retrieval_limit,
                persona.memory_policy.allow_shared_user_context,
            )
            .await
        {
            Ok(hits) => {
                for h in &hits {
                    provenance.push(RetrievalProvenanceEntry {
                        source_system: if h.is_shared_user_context {
                            "palace_shared_user".to_string()
                        } else {
                            "palace_private".to_string()
                        },
                        reference_id: h.drawer_id.clone(),
                        mode: h.retrieval_mode.clone(),
                        similarity: h.similarity,
                        note: format!("wing={} room={} src={}", h.wing, h.room, h.source_file),
                    });
                }
                let _ = self.repo.log_activity(
                    persona_id,
                    "palace",
                    "retrieve_memories",
                    &ns.wing,
                    "ok",
                    &format!("Retrieved {} drawer(s)", hits.len()),
                );
                (hits, true)
            }
            Err(e) => {
                let _ = self.repo.log_activity(
                    persona_id,
                    "palace",
                    "retrieve_memories",
                    &ns.wing,
                    "unavailable",
                    &e.to_string(),
                );
                (Vec::new(), false)
            }
        };

        let recent_diary_entries = if palace_available {
            self.palace.read_diaries(&ns, 5).await.unwrap_or_default()
        } else {
            Vec::new()
        };

        let preferences = if palace_available {
            self.palace
                .retrieve_memories(&ns, user_query, Some(ROOM_PREFERENCES), 4, persona.memory_policy.allow_shared_user_context)
                .await
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        // Retrieve Memoria historical records (NEVER mutates Bhava!)
        let mut memoria_available = false;
        let mut emotional_trajectory = Vec::new();
        let mut relationship_history = Vec::new();

        match self
            .memoria
            .query_by_kind(&persona.memoria_namespace, KIND_EMOTIONAL_TRANSITION, 32)
            .await
        {
            Ok(recs) => {
                memoria_available = true;
                for r in &recs {
                    if let Some(pt) = trajectory_point_from_memoria(r) {
                        emotional_trajectory.push(pt);
                    }
                    provenance.push(RetrievalProvenanceEntry {
                        source_system: "memoria_emotional_history".to_string(),
                        reference_id: r.memory_id.clone(),
                        mode: "structured_query".to_string(),
                        similarity: r.score.unwrap_or(1.0),
                        note: "historical_trajectory_read_only".to_string(),
                    });
                }
                let _ = self.repo.log_activity(
                    persona_id,
                    "memoria",
                    "retrieve_emotional_trajectory",
                    &persona.memoria_namespace,
                    "ok",
                    &format!("Loaded {} historical emotional records", recs.len()),
                );
            }
            Err(e) => {
                let _ = self.repo.log_activity(
                    persona_id,
                    "memoria",
                    "retrieve_emotional_trajectory",
                    &persona.memoria_namespace,
                    "unavailable",
                    &e.to_string(),
                );
            }
        }

        if memoria_available {
            if let Ok(rel_recs) = self
                .memoria
                .query_by_kind(&persona.memoria_namespace, KIND_RELATIONSHIP_EVENT, 16)
                .await
            {
                relationship_history = rel_recs;
            }
            if let Ok(sem_recs) = self
                .memoria
                .retrieve_memories(&persona.memoria_namespace, user_query, 6)
                .await
            {
                for r in sem_recs {
                    provenance.push(RetrievalProvenanceEntry {
                        source_system: "memoria_semantic".to_string(),
                        reference_id: r.memory_id.clone(),
                        mode: "semantic_retrieve".to_string(),
                        similarity: r.score.unwrap_or(0.5),
                        note: r.memory_type,
                    });
                }
            }
        }

        let significant_experiences = self
            .repo
            .list_experiences(persona_id, 16)?
            .into_iter()
            .map(|e| ExperienceTimelineItem {
                experience_id: e.experience_id,
                title: e.title,
                occurred_at: e.occurred_at,
                category: e.category,
                description: e.description,
                emotional_relevance: e.emotional_relevance,
                palace_ref: e.palace_ref,
                memoria_ref: e.memoria_ref,
                provenance: e.provenance_json,
            })
            .collect();

        let beliefs = persona
            .bhava_config
            .identity
            .get(bhava::archetype::IdentityLayer::Soul)
            .into_iter()
            .chain(
                persona
                    .bhava_config
                    .identity
                    .get(bhava::archetype::IdentityLayer::Spirit),
            )
            .map(str::to_string)
            .collect();

        Ok(PersonaMemoryContext {
            persona_id,
            conversation_id,
            session_id,
            personality_profile: bhava_snap.current_profile,
            canonical_emotional_state: bhava_snap.emotional_state,
            mood_state: bhava_snap.mood_state,
            emotional_intensity: bhava_snap.intensity,
            bhava_conditioning_prompt: conditioning,
            emotional_trajectory,
            relationship_state: bhava_snap.relationship,
            relationship_history,
            significant_experiences,
            relevant_memories,
            recent_diary_entries,
            beliefs,
            preferences,
            retrieval_provenance: provenance,
            memoria_available,
            palace_available,
            context_timestamp: Utc::now(),
        })
    }

    /// Stores a verbatim conversation turn in Palace (and optionally extracts KG triple).
    pub async fn record_verbatim_turn(
        &self,
        persona_id: Uuid,
        session_id: &str,
        turn_index: usize,
        user_text: &str,
        assistant_text: &str,
        importance: f64,
    ) -> Result<Option<String>, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let corr = Uuid::new_v4();
        if let Ok(mut sessions) = self.active_sessions.lock()
            && let Some(s) = sessions.get_mut(&persona_id) {
                s.turn_counter = s.turn_counter.max(turn_index + 1);
            }

        match self
            .palace
            .store_conversation_turn(&ns, session_id, turn_index, user_text, assistant_text, importance)
            .await
        {
            Ok(drawer_id) => {
                let _ = self.repo.log_activity(
                    persona_id,
                    "palace",
                    "store_conversation_turn",
                    &drawer_id,
                    "ok",
                    &format!("Verbatim turn {turn_index} stored"),
                );
                self.event_bus.publish(AppEventEnvelope::new(
                    Some(persona_id),
                    Some(session_id.to_string()),
                    SubsystemKind::Palace,
                    corr,
                    AppEventKind::MemoryPersisted {
                        subsystem: SubsystemKind::Palace,
                        reference_id: drawer_id.clone(),
                    },
                ));
                Ok(Some(drawer_id))
            }
            Err(e) => {
                let now = Utc::now();
                let key = format!("palace_turn:{persona_id}:{session_id}:{turn_index}");
                let payload = OutboxPayload::PalaceExperienceDrawer {
                    persona_id,
                    palace_ns: persona.palace_namespace,
                    memoria_ns: persona.memoria_namespace,
                    room: crate::memory::persona::ROOM_CONVERSATIONS.to_string(),
                    source_file: format!("session:{session_id}"),
                    chunk_index: turn_index,
                    content: format!("User: {user_text}\nAssistant: {assistant_text}"),
                    importance,
                };
                self.enqueue_outbox_op(
                    persona_id,
                    "palace",
                    "store_conversation_turn",
                    &key,
                    &payload,
                    Some(&e.to_string()),
                )?;
                let _ = now;
                Ok(None)
            }
        }
    }

    /// Operation 4: Stores original experience in Palace and linked record in Memoria (or outbox).
    pub async fn record_conversation_experience(
        &self,
        persona_id: Uuid,
        session_id: &str,
        input: ExperienceInput,
    ) -> Result<ExperienceTimelineItem, OrchestratorError> {
        let corr = Uuid::new_v4();
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let experience_id = Uuid::new_v4();
        let now = Utc::now();
        let room = input
            .room
            .clone()
            .unwrap_or_else(|| ROOM_EXPERIENCES.to_string());
        let source_file = input
            .source_file
            .clone()
            .unwrap_or_else(|| format!("experience:{experience_id}"));
        let content = format!("[{}] {}\n{}", input.category, input.title, input.description);

        let palace_ref = match self
            .palace
            .store_memory_drawer(
                &ns,
                &room,
                &source_file,
                0,
                &content,
                (input.emotional_relevance as f64 * 5.0).clamp(1.0, 5.0),
            )
            .await
        {
            Ok(drawer_id) => {
                if let Some((sub, pred, obj)) = &input.kg_triple {
                    let _ = self
                        .palace
                        .add_knowledge_triple(
                            &ns,
                            sub,
                            pred,
                            obj,
                            0.9,
                            Some(&drawer_id),
                        )
                        .await;
                }
                drawer_id
            }
            Err(e) => {
                let fallback_ref = format!("pending_palace:{experience_id}");
                let key = format!("palace_exp:{experience_id}");
                let payload = OutboxPayload::PalaceExperienceDrawer {
                    persona_id,
                    palace_ns: persona.palace_namespace.clone(),
                    memoria_ns: persona.memoria_namespace.clone(),
                    room,
                    source_file,
                    chunk_index: 0,
                    content: content.clone(),
                    importance: (input.emotional_relevance as f64 * 5.0).clamp(1.0, 5.0),
                };
                self.enqueue_outbox_op(
                    persona_id,
                    "palace",
                    "store_experience",
                    &key,
                    &payload,
                    Some(&e.to_string()),
                )?;
                fallback_ref
            }
        };

        let provenance = json!({
            "persona_id": persona_id,
            "session_id": session_id,
            "palace_drawer_ref": palace_ref,
            "recorded_at": now.to_rfc3339(),
        })
        .to_string();

        let mut memoria_ref = None;
        let mut outbox_op = None;
        let mem_rec = SignificantExperienceRecord {
            experience_id,
            persona_id,
            session_id: session_id.to_string(),
            timestamp: now,
            title: input.title.clone(),
            category: input.category.clone(),
            description: input.description.clone(),
            emotional_relevance: input.emotional_relevance,
            palace_drawer_ref: palace_ref.clone(),
            provenance: provenance.clone(),
        };

        if input.significant_for_memoria {
            let idem_key = format!("exp:{persona_id}:{experience_id}");
            match self
                .memoria
                .store_significant_experience(&persona.memoria_namespace, &idem_key, &mem_rec)
                .await
            {
                Ok(receipt) => {
                    memoria_ref = Some(receipt.memory_id.clone());
                    let _ = self.repo.log_activity(
                        persona_id,
                        "memoria",
                        "store_significant_experience",
                        &receipt.memory_id,
                        "ok",
                        &input.title,
                    );
                }
                Err(e) => {
                    let payload = OutboxPayload::MemoriaSignificantExperience {
                        persona_ns: persona.memoria_namespace.clone(),
                        record: mem_rec.clone(),
                    };
                    outbox_op = Some(PendingSyncOp {
                        id: Uuid::new_v4(),
                        idempotency_key: idem_key.clone(),
                        persona_id,
                        target_subsystem: "memoria".to_string(),
                        op_type: "store_significant_experience".to_string(),
                        payload_json: serde_json::to_string(&payload)?,
                        status: SyncOpStatus::Retrying,
                        retry_count: 1,
                        max_retries: 8,
                        next_retry_at: Utc::now() + Duration::seconds(2),
                        last_error: Some(e.to_string()),
                        created_at: now,
                        updated_at: now,
                    });
                    let _ = self.repo.log_activity(
                        persona_id,
                        "memoria",
                        "store_significant_experience",
                        &idem_key,
                        "queued_outbox",
                        &e.to_string(),
                    );
                    self.event_bus.publish(AppEventEnvelope::new(
                        Some(persona_id),
                        Some(session_id.to_string()),
                        SubsystemKind::Memoria,
                        corr,
                        AppEventKind::SynchronizationFailed {
                            subsystem: SubsystemKind::Memoria,
                            idempotency_key: idem_key,
                            error: e.to_string(),
                        },
                    ));
                }
            }
        }

        let local_row = LocalExperienceRow {
            experience_id,
            persona_id,
            title: input.title.clone(),
            occurred_at: now,
            category: input.category.clone(),
            description: input.description.clone(),
            emotional_relevance: input.emotional_relevance,
            palace_ref: palace_ref.clone(),
            memoria_ref: memoria_ref.clone(),
            provenance_json: provenance.clone(),
        };
        self.repo
            .upsert_experience_and_enqueue(&local_row, outbox_op.as_ref())?;

        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id.to_string()),
            SubsystemKind::Palace,
            corr,
            AppEventKind::ExperienceRecorded {
                experience_id,
                palace_ref: palace_ref.clone(),
                memoria_ref: memoria_ref.clone(),
            },
        ));

        Ok(ExperienceTimelineItem {
            experience_id,
            title: input.title,
            occurred_at: now,
            category: input.category,
            description: input.description,
            emotional_relevance: input.emotional_relevance,
            palace_ref,
            memoria_ref,
            provenance,
        })
    }

    /// Operation 5: Full 12-step emotional event pipeline (Bhava sole canonical authority).
    pub async fn process_emotional_event(
        &self,
        persona_id: Uuid,
        session_id: &str,
        proposal: EmotionalEventProposal,
        palace_refs: Vec<String>,
    ) -> Result<EmotionalTransitionOutput, OrchestratorError> {
        let corr = Uuid::new_v4();
        let persona = self.require_persona(persona_id)?;

        // Steps 3..5: Validate proposal before Bhava sees it
        let validated =
            EmotionalEventInterpreter::validate(proposal, &persona.emotional_config)?;

        // Steps 6..8: Submit to Bhava, let Bhava calculate resulting state, retrieve canonical state
        let output = self
            .bhava
            .process_validated_proposal(&persona, &validated)?;

        // Step 9: Create versioned HistoricalEmotionalRecord
        let event_id = Uuid::new_v4();
        let now = Utc::now();
        let hist_record = HistoricalEmotionalRecord {
            event_id,
            persona_id,
            session_id: session_id.to_string(),
            timestamp: now,
            previous_state_ref: output.previous_state_ref.clone(),
            resulting_state: output.resulting_state.clone(),
            mood_label: output.mood_label,
            intensity: output.intensity,
            triggering_event: validated.description.clone(),
            classification: validated.classification.clone(),
            significance: validated.significance,
            bhava_version: output.bhava_version.clone(),
            provenance: validated.source.clone(),
            confidence: validated.confidence,
            palace_source_refs: palace_refs.clone(),
        };

        let idem_key = format!("emo:{persona_id}:{event_id}");
        let resulting_state_json = serde_json::to_string(&output.resulting_state)?;
        let palace_refs_json = serde_json::to_string(&palace_refs)?;

        // Step 10 & 11: Persist in Memoria & verify, or persist durable outbox op
        let (memoria_id, sync_status, outbox_op) = match self
            .memoria
            .store_emotional_transition(&persona.memoria_namespace, &idem_key, &hist_record)
            .await
        {
            Ok(receipt) => {
                let _ = self.repo.log_activity(
                    persona_id,
                    "memoria",
                    "store_emotional_transition",
                    &receipt.memory_id,
                    "ok",
                    &format!("mood={} intensity={:.2}", output.mood_label, output.intensity),
                );
                (Some(receipt.memory_id), "synced".to_string(), None)
            }
            Err(e) => {
                let payload = OutboxPayload::MemoriaEmotionalTransition {
                    persona_ns: persona.memoria_namespace.clone(),
                    record: hist_record.clone(),
                };
                let op = PendingSyncOp {
                    id: Uuid::new_v4(),
                    idempotency_key: idem_key.clone(),
                    persona_id,
                    target_subsystem: "memoria".to_string(),
                    op_type: "store_emotional_transition".to_string(),
                    payload_json: serde_json::to_string(&payload)?,
                    status: SyncOpStatus::Retrying,
                    retry_count: 1,
                    max_retries: 8,
                    next_retry_at: now + Duration::seconds(2),
                    last_error: Some(e.to_string()),
                    created_at: now,
                    updated_at: now,
                };
                let _ = self.repo.log_activity(
                    persona_id,
                    "memoria",
                    "store_emotional_transition",
                    &idem_key,
                    "queued_outbox",
                    &e.to_string(),
                );
                self.event_bus.publish(AppEventEnvelope::new(
                    Some(persona_id),
                    Some(session_id.to_string()),
                    SubsystemKind::Memoria,
                    corr,
                    AppEventKind::SynchronizationFailed {
                        subsystem: SubsystemKind::Memoria,
                        idempotency_key: idem_key.clone(),
                        error: e.to_string(),
                    },
                ));
                (None, "pending_sync".to_string(), Some(op))
            }
        };

        let audit_row = EmotionalTransitionAuditRow {
            event_id,
            persona_id,
            session_id: session_id.to_string(),
            timestamp: now,
            prev_state_ref: output.previous_state_ref.clone(),
            resulting_state_json,
            trigger_desc: validated.description.clone(),
            classification: validated.classification.clone(),
            significance: validated.significance,
            bhava_version: output.bhava_version.clone(),
            provenance: validated.source.clone(),
            confidence: validated.confidence,
            palace_refs_json,
            memoria_id: memoria_id.clone(),
            sync_status,
        };
        self.repo
            .record_transition_audit_and_enqueue(&audit_row, outbox_op.as_ref())?;

        // Emit PersonalityChanged for any experience-driven trait shifts computed by Bhava GrowthLedger
        for shift in &output.trait_shifts {
            let _ = self
                .persist_trait_shift_to_memoria(&persona, shift, &validated.description)
                .await;
            self.event_bus.publish(AppEventEnvelope::new(
                Some(persona_id),
                Some(session_id.to_string()),
                SubsystemKind::Bhava,
                corr,
                AppEventKind::PersonalityChanged {
                    trait_name: format!("{:?}", shift.trait_kind),
                    previous_level: format!("{:?}", shift.previous_level),
                    new_level: format!("{:?}", shift.new_level),
                },
            ));
        }

        // Step 12: Emit EmotionalStateChanged so Persona State Inspector updates immediately
        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id.to_string()),
            SubsystemKind::Bhava,
            corr,
            AppEventKind::EmotionalStateChanged {
                mood_label: output.mood_label.to_string(),
                intensity: output.intensity,
                trigger: validated.description.clone(),
            },
        ));

        Ok(output)
    }

    /// Operation 6: Records validated personality profile update through Bhava + Memoria.
    pub async fn record_personality_development(
        &self,
        persona_id: Uuid,
        new_profile: PersonalityProfile,
        archetype: CosmicArchetype,
        identity: IdentityContent,
        trigger: &str,
    ) -> Result<Vec<TraitShiftEvent>, OrchestratorError> {
        let corr = Uuid::new_v4();
        let mut persona = self.require_persona(persona_id)?;
        let shifts = self.bhava.update_personality_profile(
            &persona,
            new_profile.clone(),
            archetype,
            identity.clone(),
        )?;
        persona.bhava_config.profile = new_profile;
        persona.bhava_config.archetype = archetype;
        persona.bhava_config.identity = identity;
        persona.config_version += 1;
        persona.updated_at = Utc::now();
        self.repo.save_persona(&persona)?;

        for shift in &shifts {
            self.persist_trait_shift_to_memoria(&persona, shift, trigger)
                .await?;
            self.event_bus.publish(AppEventEnvelope::new(
                Some(persona_id),
                None,
                SubsystemKind::Bhava,
                corr,
                AppEventKind::PersonalityChanged {
                    trait_name: format!("{:?}", shift.trait_kind),
                    previous_level: format!("{:?}", shift.previous_level),
                    new_level: format!("{:?}", shift.new_level),
                },
            ));
        }
        if !shifts.is_empty() {
            let snap_name = format!("milestone_personality_{}", Utc::now().timestamp());
            let _ = self
                .create_persona_snapshot(
                    persona_id,
                    &snap_name,
                    &format!("Personality milestone: {trigger}"),
                    true,
                )
                .await;
        }
        Ok(shifts)
    }

    async fn persist_trait_shift_to_memoria(
        &self,
        persona: &Persona,
        shift: &TraitShiftEvent,
        trigger: &str,
    ) -> Result<(), OrchestratorError> {
        let snap = self.bhava.canonical_snapshot(persona)?;
        let event_id = Uuid::new_v4();
        let now = Utc::now();
        let rec = PersonalityDevelopmentRecord {
            event_id,
            persona_id: persona.id,
            timestamp: now,
            trait_name: format!("{:?}", shift.trait_kind),
            previous_level: format!("{:?}", shift.previous_level),
            new_level: format!("{:?}", shift.new_level),
            trigger: trigger.to_string(),
            baseline_profile: Some(snap.baseline_profile),
            resulting_profile: snap.current_profile,
            provenance: "bhava_authority".to_string(),
        };
        let idem_key = format!("pdev:{}:{event_id}", persona.id);
        if let Err(e) = self
            .memoria
            .store_personality_development(&persona.memoria_namespace, &idem_key, &rec)
            .await
        {
            let payload = OutboxPayload::MemoriaPersonalityDev {
                persona_ns: persona.memoria_namespace.clone(),
                record: rec,
            };
            self.enqueue_outbox_op(
                persona.id,
                "memoria",
                "store_personality_development",
                &idem_key,
                &payload,
                Some(&e.to_string()),
            )?;
        }
        Ok(())
    }

    /// Operation 7: Updates relationship via Bhava, stores milestone in Palace & Memoria.
    pub async fn record_relationship_event(
        &self,
        persona_id: Uuid,
        session_id: &str,
        category: &str,
        description: &str,
        affinity_delta: f32,
        trust_delta: f32,
        rel_type: Option<RelationshipType>,
    ) -> Result<bhava::relationship::Relationship, OrchestratorError> {
        let corr = Uuid::new_v4();
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let rel = self
            .bhava
            .update_relationship(&persona, affinity_delta, trust_delta, rel_type)?;

        let content = format!(
            "[RelationshipMilestone:{category}] affinity={:.2} trust={:.2} interactions={} — {description}",
            rel.affinity, rel.trust, rel.interaction_count
        );
        let _ = self
            .palace
            .store_memory_drawer(
                &ns,
                ROOM_RELATIONSHIPS,
                &format!("rel:{session_id}:{}", Utc::now().timestamp_millis()),
                0,
                &content,
                4.0,
            )
            .await;

        let event_id = Uuid::new_v4();
        let rec = RelationshipEventRecord {
            event_id,
            persona_id,
            session_id: session_id.to_string(),
            timestamp: Utc::now(),
            category: category.to_string(),
            description: description.to_string(),
            affinity: rel.affinity,
            trust: rel.trust,
            interaction_count: rel.interaction_count,
            provenance: "bhava_relationship".to_string(),
        };
        let idem_key = format!("rel:{persona_id}:{event_id}");
        if let Err(e) = self
            .memoria
            .store_relationship_event(&persona.memoria_namespace, &idem_key, &rec)
            .await
        {
            let payload = OutboxPayload::MemoriaRelationshipEvent {
                persona_ns: persona.memoria_namespace.clone(),
                record: rec,
            };
            self.enqueue_outbox_op(
                persona_id,
                "memoria",
                "store_relationship_event",
                &idem_key,
                &payload,
                Some(&e.to_string()),
            )?;
        }

        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            Some(session_id.to_string()),
            SubsystemKind::Bhava,
            corr,
            AppEventKind::RelationshipChanged {
                affinity: rel.affinity,
                trust: rel.trust,
                interaction_count: rel.interaction_count,
            },
        ));
        Ok(rel)
    }

    /// Operation 8: Retrieves versioned history from Memoria + local pending audits (never mutating Bhava).
    pub async fn retrieve_persona_history(
        &self,
        persona_id: Uuid,
        range: HistoryRange,
    ) -> Result<PersonaHistoryReport, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let session_start = self.active_session(persona_id).map(|s| s.started_at);
        let cutoff = range.cutoff(session_start);
        let mut missing_notes = Vec::new();
        let mut trajectory = Vec::new();
        let mut personality_dev = Vec::new();
        let mut relationship_hist = Vec::new();
        let mut snapshots = Vec::new();
        let mut branches = Vec::new();
        let mut memoria_reachable = false;

        match self
            .memoria
            .query_by_kind(&persona.memoria_namespace, KIND_EMOTIONAL_TRANSITION, 200)
            .await
        {
            Ok(recs) => {
                memoria_reachable = true;
                for r in recs {
                    if let Some(pt) = trajectory_point_from_memoria(&r)
                        && cutoff.is_none_or(|c| pt.timestamp >= c) {
                            trajectory.push(pt);
                        }
                }
            }
            Err(e) => {
                missing_notes.push(format!("Memoria unavailable: {e}"));
            }
        }

        if memoria_reachable {
            personality_dev = self
                .memoria
                .query_by_kind(&persona.memoria_namespace, KIND_PERSONALITY_DEVELOPMENT, 100)
                .await
                .unwrap_or_default();
            relationship_hist = self
                .memoria
                .query_by_kind(&persona.memoria_namespace, KIND_RELATIONSHIP_EVENT, 100)
                .await
                .unwrap_or_default();
            snapshots = self
                .memoria
                .list_snapshots(&persona.memoria_namespace)
                .await
                .unwrap_or_default();
            branches = self
                .memoria
                .list_branches(&persona.memoria_namespace)
                .await
                .unwrap_or_default();
        }

        // Supplement unsynced local transition audits clearly tagged as LocalAuditPendingSync
        // so recent transitions remain visible during Memoria outages without misrepresenting source.
        let audits = self.repo.list_transition_audits(persona_id, 200)?;
        for a in audits {
            if a.sync_status != "synced" || !memoria_reachable {
                if cutoff.is_some_and(|c| a.timestamp < c) {
                    continue;
                }
                if let Ok(st) = serde_json::from_str::<EmotionalState>(&a.resulting_state_json) {
                    trajectory.push(TrajectoryPoint {
                        timestamp: a.timestamp,
                        mood_label: st.classify().to_string(),
                        joy: st.mood.joy,
                        arousal: st.mood.arousal,
                        dominance: st.mood.dominance,
                        trust: st.mood.trust,
                        interest: st.mood.interest,
                        frustration: st.mood.frustration,
                        intensity: st.mood.intensity(),
                        trigger: a.trigger_desc,
                        source: if a.sync_status == "synced" {
                            "LocalAuditMirror".to_string()
                        } else {
                            "LocalAuditPendingSync".to_string()
                        },
                    });
                }
            }
        }
        trajectory.sort_by_key(|t| t.timestamp);
        if trajectory.is_empty() {
            missing_notes.push(format!(
                "No emotional trajectory records recorded for range '{}'.",
                range.label()
            ));
        }

        let significant_experiences: Vec<ExperienceTimelineItem> = self
            .repo
            .list_experiences(persona_id, 200)?
            .into_iter()
            .filter(|e| cutoff.is_none_or(|c| e.occurred_at >= c))
            .map(|e| ExperienceTimelineItem {
                experience_id: e.experience_id,
                title: e.title,
                occurred_at: e.occurred_at,
                category: e.category,
                description: e.description,
                emotional_relevance: e.emotional_relevance,
                palace_ref: e.palace_ref,
                memoria_ref: e.memoria_ref,
                provenance: e.provenance_json,
            })
            .collect();

        Ok(PersonaHistoryReport {
            persona_id,
            range,
            memoria_reachable,
            emotional_trajectory: trajectory,
            personality_development: personality_dev,
            relationship_history: relationship_hist,
            significant_experiences,
            snapshots,
            branches,
            missing_data_notes: missing_notes,
        })
    }

    /// Operation 9: Creates a Memoria versioned snapshot.
    pub async fn create_persona_snapshot(
        &self,
        persona_id: Uuid,
        name: &str,
        description: &str,
        automatic: bool,
    ) -> Result<MemoriaSnapshotInfo, OrchestratorError> {
        let corr = Uuid::new_v4();
        let persona = self.require_persona(persona_id)?;
        let info = self
            .memoria
            .create_snapshot(&persona.memoria_namespace, name, description)
            .await?;
        let _ = self.repo.log_activity(
            persona_id,
            "memoria",
            "create_snapshot",
            &info.name,
            "ok",
            description,
        );
        self.event_bus.publish(AppEventEnvelope::new(
            Some(persona_id),
            None,
            SubsystemKind::Memoria,
            corr,
            AppEventKind::MemoriaSnapshotCreated {
                snapshot_name: info.name.clone(),
                automatic,
            },
        ));
        Ok(info)
    }

    /// Operation 10: Compares a Memoria snapshot against HEAD.
    pub async fn compare_persona_snapshots(
        &self,
        persona_id: Uuid,
        snapshot_name: &str,
    ) -> Result<SnapshotComparison, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let diff = self
            .memoria
            .diff_snapshot(&persona.memoria_namespace, snapshot_name)
            .await?;
        Ok(SnapshotComparison {
            snapshot_name: snapshot_name.to_string(),
            diff,
        })
    }

    pub async fn create_branch(
        &self,
        persona_id: Uuid,
        branch_name: &str,
        from_snapshot: Option<&str>,
    ) -> Result<MemoriaBranchInfo, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        self.memoria
            .create_branch(&persona.memoria_namespace, branch_name, from_snapshot)
            .await
            .map_err(Into::into)
    }

    pub async fn diff_branch(
        &self,
        persona_id: Uuid,
        branch_name: &str,
    ) -> Result<MemoriaDiffResult, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        self.memoria
            .diff_branch(&persona.memoria_namespace, branch_name)
            .await
            .map_err(Into::into)
    }

    pub async fn merge_branch(
        &self,
        persona_id: Uuid,
        branch_name: &str,
    ) -> Result<serde_json::Value, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        self.memoria
            .merge_branch(&persona.memoria_namespace, branch_name)
            .await
            .map_err(Into::into)
    }

    pub async fn run_memoria_governance(
        &self,
        persona_id: Uuid,
    ) -> Result<serde_json::Value, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let res = self
            .memoria
            .run_governance(&persona.memoria_namespace)
            .await?;
        let _ = self.repo.log_activity(
            persona_id,
            "memoria",
            "governance",
            &persona.memoria_namespace,
            "ok",
            "Executed Memoria governance check",
        );
        Ok(res)
    }

    /// Explicit, validated historical rollback.
    /// Memoria rollback NEVER silently modifies Bhava; Bhava restoration happens ONLY
    /// when `restore_bhava_state` is explicitly provided and passes Bhava validation.
    pub async fn validated_historical_rollback(
        &self,
        persona_id: Uuid,
        snapshot_name: &str,
        restore_bhava_state: Option<(EmotionalState, Option<PersonalityProfile>)>,
        reason: &str,
    ) -> Result<CanonicalBhavaSnapshot, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let _ = self
            .memoria
            .rollback_snapshot(&persona.memoria_namespace, snapshot_name)
            .await?;

        if let Some((state, profile_opt)) = restore_bhava_state {
            let snap = self.bhava.apply_validated_historical_rollback(
                &persona,
                state,
                profile_opt,
                reason,
            )?;
            let _ = self.repo.log_activity(
                persona_id,
                "bhava",
                "validated_historical_rollback",
                snapshot_name,
                "ok",
                reason,
            );
            self.event_bus.publish(AppEventEnvelope::new(
                Some(persona_id),
                None,
                SubsystemKind::Bhava,
                Uuid::new_v4(),
                AppEventKind::EmotionalStateChanged {
                    mood_label: snap.mood_state.to_string(),
                    intensity: snap.intensity,
                    trigger: format!("Validated rollback to '{snapshot_name}': {reason}"),
                },
            ));
            Ok(snap)
        } else {
            // Only Memoria history was rolled back; Bhava remains untouched.
            self.bhava.canonical_snapshot(&persona).map_err(Into::into)
        }
    }

    /// Operation 11: Startup reconciliation and crash recovery.
    pub async fn recover_incomplete_operations(&self) -> Result<RecoveryReport, OrchestratorError> {
        let interrupted = self.repo.find_interrupted_active_conversations()?;
        let mut recovered_convs = 0usize;
        for conv in interrupted {
            let now = Utc::now();
            self.repo.update_conversation_status(
                conv.id,
                ConversationStatus::Interrupted,
                Some(now),
            )?;
            if let Ok(Some(persona)) = self.repo.get_persona(conv.persona_id) {
                let ns = self.namespace_for(&persona);
                let msgs = self.repo.list_messages(conv.id, 100)?;
                let note = format!(
                    "Recovered interrupted session {} started at {} ({} messages persisted locally).",
                    conv.session_id,
                    conv.started_at.to_rfc3339(),
                    msgs.len()
                );
                let _ = self
                    .palace
                    .write_session_diary(&ns, &conv.session_id, "crash_recovery", &note, now)
                    .await;
                let _ = self.repo.log_activity(
                    conv.persona_id,
                    "orchestrator",
                    "crash_recovery",
                    &conv.session_id,
                    "recovered",
                    &note,
                );
            }
            recovered_convs += 1;
        }

        let sync_report = self.synchronize_all_pending().await?;
        Ok(RecoveryReport {
            interrupted_conversations_recovered: recovered_convs,
            sync_report,
        })
    }

    /// Operation 12: Drains pending synchronization outbox for a persona with idempotency.
    pub async fn synchronize_persona_history(
        &self,
        persona_id: Uuid,
    ) -> Result<SyncReport, OrchestratorError> {
        self.synchronize_scope(Some(persona_id)).await
    }

    pub async fn synchronize_all_pending(&self) -> Result<SyncReport, OrchestratorError> {
        self.synchronize_scope(None).await
    }

    async fn synchronize_scope(
        &self,
        persona_id: Option<Uuid>,
    ) -> Result<SyncReport, OrchestratorError> {
        let now = Utc::now();
        let due_ops = self.repo.list_due_sync_ops(persona_id, now)?;
        let mut attempted = 0usize;
        let mut succeeded = 0usize;
        let mut failed = 0usize;
        let mut recovered_by_sub: HashMap<(Uuid, String), usize> = HashMap::new();

        for op in due_ops {
            attempted += 1;
            if self.repo.has_idempotency_receipt(&op.idempotency_key)? {
                self.repo.mark_sync_op_completed(
                    &op.idempotency_key,
                    &op.target_subsystem,
                    "already_receipted",
                )?;
                succeeded += 1;
                continue;
            }
            match self.execute_outbox_op(&op).await {
                Ok(remote_id) => {
                    self.repo.mark_sync_op_completed(
                        &op.idempotency_key,
                        &op.target_subsystem,
                        &remote_id,
                    )?;
                    if op.op_type == "store_emotional_transition" {
                        if let Ok(OutboxPayload::MemoriaEmotionalTransition { record, .. }) =
                            serde_json::from_str::<OutboxPayload>(&op.payload_json)
                        {
                            let _ = self
                                .repo
                                .mark_transition_synced(record.event_id, &remote_id);
                        }
                    } else if op.op_type == "store_significant_experience"
                        && let Ok(OutboxPayload::MemoriaSignificantExperience { record, .. }) =
                            serde_json::from_str::<OutboxPayload>(&op.payload_json)
                        {
                            let _ = self
                                .repo
                                .update_experience_memoria_ref(record.experience_id, &remote_id);
                        }
                    let _ = self.repo.log_activity(
                        op.persona_id,
                        &op.target_subsystem,
                        &format!("outbox_sync:{}", op.op_type),
                        &remote_id,
                        "ok",
                        &format!("Synchronized key {}", op.idempotency_key),
                    );
                    *recovered_by_sub
                        .entry((op.persona_id, op.target_subsystem.clone()))
                        .or_insert(0) += 1;
                    succeeded += 1;
                }
                Err(err_msg) => {
                    let backoff_secs = 2i64.saturating_pow((op.retry_count + 1).min(8)).min(300);
                    self.repo.mark_sync_op_failed(
                        &op.idempotency_key,
                        &err_msg,
                        Utc::now() + Duration::seconds(backoff_secs),
                    )?;
                    failed += 1;
                }
            }
        }

        for ((pid, sub_str), count) in recovered_by_sub {
            let sub = if sub_str == "palace" {
                SubsystemKind::Palace
            } else {
                SubsystemKind::Memoria
            };
            self.event_bus.publish(AppEventEnvelope::new(
                Some(pid),
                None,
                sub,
                Uuid::new_v4(),
                AppEventKind::SynchronizationRecovered {
                    subsystem: sub,
                    recovered_count: count,
                },
            ));
        }

        let remaining = self.repo.list_all_pending_sync_ops(persona_id)?.len();
        Ok(SyncReport {
            attempted,
            succeeded,
            failed,
            remaining_pending: remaining,
        })
    }

    async fn execute_outbox_op(&self, op: &PendingSyncOp) -> Result<String, String> {
        let payload: OutboxPayload =
            serde_json::from_str(&op.payload_json).map_err(|e| e.to_string())?;
        match payload {
            OutboxPayload::MemoriaEmotionalTransition { persona_ns, record } => {
                let r = self
                    .memoria
                    .store_emotional_transition(&persona_ns, &op.idempotency_key, &record)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(r.memory_id)
            }
            OutboxPayload::MemoriaPersonalityDev { persona_ns, record } => {
                let r = self
                    .memoria
                    .store_personality_development(&persona_ns, &op.idempotency_key, &record)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(r.memory_id)
            }
            OutboxPayload::MemoriaRelationshipEvent { persona_ns, record } => {
                let r = self
                    .memoria
                    .store_relationship_event(&persona_ns, &op.idempotency_key, &record)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(r.memory_id)
            }
            OutboxPayload::MemoriaSignificantExperience { persona_ns, record } => {
                let r = self
                    .memoria
                    .store_significant_experience(&persona_ns, &op.idempotency_key, &record)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(r.memory_id)
            }
            OutboxPayload::PalaceExperienceDrawer {
                persona_id,
                palace_ns,
                memoria_ns,
                room,
                source_file,
                chunk_index,
                content,
                importance,
            } => {
                let ns = PersonaMemoryNamespace::for_persona(
                    &self.palace_root,
                    persona_id,
                    &palace_ns,
                    &memoria_ns,
                );
                self.palace
                    .store_memory_drawer(&ns, &room, &source_file, chunk_index, &content, importance)
                    .await
                    .map_err(|e| e.to_string())
            }
            OutboxPayload::PalaceDiary {
                persona_id,
                palace_ns,
                memoria_ns,
                session_id,
                topic,
                entry,
                timestamp,
            } => {
                let ns = PersonaMemoryNamespace::for_persona(
                    &self.palace_root,
                    persona_id,
                    &palace_ns,
                    &memoria_ns,
                );
                self.palace
                    .write_session_diary(&ns, &session_id, &topic, &entry, timestamp)
                    .await
                    .map_err(|e| e.to_string())
            }
        }
    }

    fn enqueue_outbox_op(
        &self,
        persona_id: Uuid,
        target_subsystem: &str,
        op_type: &str,
        idempotency_key: &str,
        payload: &OutboxPayload,
        error: Option<&str>,
    ) -> Result<(), OrchestratorError> {
        let now = Utc::now();
        let op = PendingSyncOp {
            id: Uuid::new_v4(),
            idempotency_key: idempotency_key.to_string(),
            persona_id,
            target_subsystem: target_subsystem.to_string(),
            op_type: op_type.to_string(),
            payload_json: serde_json::to_string(payload)?,
            status: SyncOpStatus::Retrying,
            retry_count: 1,
            max_retries: 8,
            next_retry_at: now + Duration::seconds(2),
            last_error: error.map(str::to_string),
            created_at: now,
            updated_at: now,
        };
        let _ = self.repo.enqueue_sync_op(&op)?;
        Ok(())
    }

    pub async fn inspect_persona_state(
        &self,
        persona_id: Uuid,
        range: HistoryRange,
    ) -> Result<PersonaInspectorSnapshot, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let bhava_snap = self.bhava.canonical_snapshot(&persona)?;
        let history = self.retrieve_persona_history(persona_id, range).await?;
        let activity_log = self.repo.list_activity(persona_id, 80)?;
        let pending_sync_ops = self.repo.list_all_pending_sync_ops(Some(persona_id))?;

        let mut bhava_health = SubsystemHealth::healthy(
            SubsystemKind::Bhava,
            format!(
                "Canonical state active (mood={}, intensity={:.2})",
                bhava_snap.mood_state, bhava_snap.intensity
            ),
        );
        bhava_health.active_namespace = Some(persona.id.to_string());

        let mut palace_health = self.palace.health_check(&ns).await;
        let palace_pending = pending_sync_ops
            .iter()
            .filter(|o| o.target_subsystem == "palace")
            .count();
        palace_health.pending_ops_count = palace_pending;
        if palace_pending > 0 && palace_health.status == HealthStatus::Healthy {
            palace_health.status = HealthStatus::Degraded;
        }

        let mut memoria_health = self.memoria.health_check(&persona.memoria_namespace).await;
        let memoria_pending = pending_sync_ops
            .iter()
            .filter(|o| o.target_subsystem == "memoria")
            .count();
        memoria_health.pending_ops_count = memoria_pending;
        if memoria_pending > 0 && memoria_health.status == HealthStatus::Healthy {
            memoria_health.status = HealthStatus::Degraded;
        }

        Ok(PersonaInspectorSnapshot {
            persona,
            bhava: bhava_snap,
            history,
            activity_log,
            pending_sync_ops,
            bhava_health,
            palace_health,
            memoria_health,
            refreshed_at: Utc::now(),
        })
    }

    pub async fn inspect_experience_detail(
        &self,
        persona_id: Uuid,
        experience_id: Uuid,
    ) -> Result<Option<ExperienceDetailView>, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        let list = self.repo.list_experiences(persona_id, 500)?;
        let Some(summary) = list.into_iter().find(|e| e.experience_id == experience_id) else {
            return Ok(None);
        };
        let palace_drawer = self
            .palace
            .get_drawer_by_id(&ns, &summary.palace_ref)
            .await
            .ok()
            .flatten();
        let memoria_records = if summary.memoria_ref.is_some() {
            self.memoria
                .retrieve_memories(&persona.memoria_namespace, &summary.title, 4)
                .await
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Ok(Some(ExperienceDetailView {
            summary,
            palace_drawer,
            memoria_records,
        }))
    }

    pub async fn delete_persona_with_policy(
        &self,
        persona_id: Uuid,
        policy: PersonaDeletePolicy,
    ) -> Result<bool, OrchestratorError> {
        let Some(persona) = self.repo.get_persona(persona_id)? else {
            return Ok(false);
        };
        if self
            .active_session(persona_id)
            .is_some()
        {
            let _ = self.deactivate_persona(persona_id).await;
        }
        let ns = self.namespace_for(&persona);
        if policy == PersonaDeletePolicy::PurgeAll {
            let _ = self.palace.delete_persona_namespace(persona_id, &ns).await;
            let _ = self
                .memoria
                .delete_persona_history(&persona.memoria_namespace)
                .await;
        }
        Ok(self.repo.delete_persona(persona_id)?)
    }

    pub async fn search_palace_for_persona(
        &self,
        persona_id: Uuid,
        query: &str,
        room_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PalaceRetrievalHit>, OrchestratorError> {
        let persona = self.require_persona(persona_id)?;
        let ns = self.namespace_for(&persona);
        self.palace
            .retrieve_memories(
                &ns,
                query,
                room_filter,
                limit,
                persona.memory_policy.allow_shared_user_context,
            )
            .await
            .map_err(Into::into)
    }
}
