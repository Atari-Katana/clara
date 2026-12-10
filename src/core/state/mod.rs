use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubsystemKind {
    Bhava,
    Palace,
    Memoria,
    Llm,
    ParakeetStt,
    KokoroTts,
    AudioIo,
    Repository,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    Healthy,
    Degraded,
    Unavailable,
    Unverified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubsystemHealth {
    pub subsystem: SubsystemKind,
    pub status: HealthStatus,
    pub detail: String,
    pub active_namespace: Option<String>,
    pub last_verified_at: Option<DateTime<Utc>>,
    pub pending_ops_count: usize,
    pub latest_snapshot: Option<String>,
}

impl SubsystemHealth {
    pub fn unverified(subsystem: SubsystemKind, detail: impl Into<String>) -> Self {
        Self {
            subsystem,
            status: HealthStatus::Unverified,
            detail: detail.into(),
            active_namespace: None,
            last_verified_at: None,
            pending_ops_count: 0,
            latest_snapshot: None,
        }
    }

    pub fn healthy(subsystem: SubsystemKind, detail: impl Into<String>) -> Self {
        Self {
            subsystem,
            status: HealthStatus::Healthy,
            detail: detail.into(),
            active_namespace: None,
            last_verified_at: Some(Utc::now()),
            pending_ops_count: 0,
            latest_snapshot: None,
        }
    }

    pub fn degraded(subsystem: SubsystemKind, detail: impl Into<String>) -> Self {
        Self {
            subsystem,
            status: HealthStatus::Degraded,
            detail: detail.into(),
            active_namespace: None,
            last_verified_at: Some(Utc::now()),
            pending_ops_count: 0,
            latest_snapshot: None,
        }
    }

    pub fn unavailable(subsystem: SubsystemKind, detail: impl Into<String>) -> Self {
        Self {
            subsystem,
            status: HealthStatus::Unavailable,
            detail: detail.into(),
            active_namespace: None,
            last_verified_at: Some(Utc::now()),
            pending_ops_count: 0,
            latest_snapshot: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateIntegrityReport {
    pub persona_id: Option<Uuid>,
    pub bhava: SubsystemHealth,
    pub palace: SubsystemHealth,
    pub memoria: SubsystemHealth,
    pub llm: SubsystemHealth,
    pub stt: SubsystemHealth,
    pub tts: SubsystemHealth,
    pub generated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryActivityEntry {
    pub id: i64,
    pub persona_id: Uuid,
    pub subsystem: String,
    pub action: String,
    pub source_ref: String,
    pub status: String,
    pub detail: String,
    pub created_at: DateTime<Utc>,
}
