use crate::core::state::SubsystemKind;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum AppEventKind {
    PersonaActivated {
        persona_name: String,
    },
    PersonaDeactivated {
        persona_name: String,
        clean_shutdown: bool,
    },
    ConversationStarted {
        conversation_id: Uuid,
    },
    ConversationCompleted {
        conversation_id: Uuid,
        clean: bool,
    },
    ExperienceRecorded {
        experience_id: Uuid,
        palace_ref: String,
        memoria_ref: Option<String>,
    },
    EmotionalStateChanged {
        mood_label: String,
        intensity: f32,
        trigger: String,
    },
    PersonalityChanged {
        trait_name: String,
        previous_level: String,
        new_level: String,
    },
    RelationshipChanged {
        affinity: f32,
        trust: f32,
        interaction_count: u32,
    },
    MemoryPersisted {
        subsystem: SubsystemKind,
        reference_id: String,
    },
    MemoriaSnapshotCreated {
        snapshot_name: String,
        automatic: bool,
    },
    SynchronizationFailed {
        subsystem: SubsystemKind,
        idempotency_key: String,
        error: String,
    },
    SynchronizationRecovered {
        subsystem: SubsystemKind,
        recovered_count: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppEventEnvelope {
    pub event_id: Uuid,
    pub persona_id: Option<Uuid>,
    pub timestamp: DateTime<Utc>,
    pub session_id: Option<String>,
    pub source: SubsystemKind,
    pub correlation_id: Uuid,
    pub kind: AppEventKind,
}

impl AppEventEnvelope {
    pub fn new(
        persona_id: Option<Uuid>,
        session_id: Option<String>,
        source: SubsystemKind,
        correlation_id: Uuid,
        kind: AppEventKind,
    ) -> Self {
        Self {
            event_id: Uuid::new_v4(),
            persona_id,
            timestamp: Utc::now(),
            session_id,
            source,
            correlation_id,
            kind,
        }
    }
}

/// Typed internal event bus. Strictly transports notifications and never serves
/// as canonical state storage.
#[derive(Clone)]
pub struct AppEventBus {
    sender: broadcast::Sender<AppEventEnvelope>,
}

impl AppEventBus {
    pub fn new(capacity: usize) -> Self {
        let (sender, _) = broadcast::channel(capacity.max(64));
        Self { sender }
    }

    pub fn publish(&self, event: AppEventEnvelope) {
        // Ignore SendError when no active subscribers are attached (e.g. headless tests).
        let _ = self.sender.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<AppEventEnvelope> {
        self.sender.subscribe()
    }
}

impl Default for AppEventBus {
    fn default() -> Self {
        Self::new(512)
    }
}
