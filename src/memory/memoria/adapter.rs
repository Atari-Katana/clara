use crate::core::state::{HealthStatus, SubsystemHealth, SubsystemKind};
use async_trait::async_trait;
use bhava::mood::{EmotionalState, MoodState};
use bhava::traits::PersonalityProfile;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum MemoriaError {
    #[error("memoria service unavailable: {0}")]
    Unavailable(String),
    #[error("memoria authentication failed: {0}")]
    Unauthorized(String),
    #[error("memoria HTTP error ({status}): {body}")]
    HttpStatus { status: u16, body: String },
    #[error("memoria MCP error: {0}")]
    Mcp(String),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("invalid namespace: {0}")]
    InvalidNamespace(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoricalEmotionalRecord {
    pub event_id: Uuid,
    pub persona_id: Uuid,
    pub session_id: String,
    pub timestamp: DateTime<Utc>,
    pub previous_state_ref: String,
    pub resulting_state: EmotionalState,
    pub mood_label: MoodState,
    pub intensity: f32,
    pub triggering_event: String,
    pub classification: String,
    pub significance: f32,
    pub bhava_version: String,
    pub provenance: String,
    pub confidence: f32,
    pub palace_source_refs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalityDevelopmentRecord {
    pub event_id: Uuid,
    pub persona_id: Uuid,
    pub timestamp: DateTime<Utc>,
    pub trait_name: String,
    pub previous_level: String,
    pub new_level: String,
    pub trigger: String,
    pub baseline_profile: Option<PersonalityProfile>,
    pub resulting_profile: PersonalityProfile,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelationshipEventRecord {
    pub event_id: Uuid,
    pub persona_id: Uuid,
    pub session_id: String,
    pub timestamp: DateTime<Utc>,
    pub category: String,
    pub description: String,
    pub affinity: f32,
    pub trust: f32,
    pub interaction_count: u32,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignificantExperienceRecord {
    pub experience_id: Uuid,
    pub persona_id: Uuid,
    pub session_id: String,
    pub timestamp: DateTime<Utc>,
    pub title: String,
    pub category: String,
    pub description: String,
    pub emotional_relevance: f32,
    pub palace_drawer_ref: String,
    pub provenance: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoriaStoredReceipt {
    pub memory_id: String,
    pub deduplicated: bool,
    pub branch: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoriaMemoryRecord {
    pub memory_id: String,
    pub content: String,
    pub memory_type: String,
    pub session_id: Option<String>,
    pub observed_at: Option<String>,
    pub source: Option<String>,
    pub score: Option<f64>,
    #[serde(default)]
    pub extra_metadata: HashMap<String, serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoriaSnapshotInfo {
    pub name: String,
    pub description: Option<String>,
    pub created_at: Option<String>,
    pub memory_count: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoriaBranchInfo {
    pub name: String,
    pub active: bool,
    pub base_snapshot: Option<String>,
    pub created_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoriaDiffResult {
    pub base: String,
    pub target: String,
    pub added_count: usize,
    pub removed_count: usize,
    pub modified_count: usize,
    pub details: serde_json::Value,
}

#[async_trait]
pub trait MemoriaHistoryStore: Send + Sync {
    async fn health_check(&self, persona_ns: &str) -> SubsystemHealth;

    async fn store_emotional_transition(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &HistoricalEmotionalRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError>;

    async fn store_personality_development(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &PersonalityDevelopmentRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError>;

    async fn store_relationship_event(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &RelationshipEventRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError>;

    async fn store_significant_experience(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &SignificantExperienceRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError>;

    async fn retrieve_memories(
        &self,
        persona_ns: &str,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<MemoriaMemoryRecord>, MemoriaError>;

    async fn query_by_kind(
        &self,
        persona_ns: &str,
        kind: &str,
        limit: usize,
    ) -> Result<Vec<MemoriaMemoryRecord>, MemoriaError>;

    async fn create_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
        description: &str,
    ) -> Result<MemoriaSnapshotInfo, MemoriaError>;

    async fn list_snapshots(
        &self,
        persona_ns: &str,
    ) -> Result<Vec<MemoriaSnapshotInfo>, MemoriaError>;

    async fn diff_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<MemoriaDiffResult, MemoriaError>;

    async fn rollback_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<serde_json::Value, MemoriaError>;

    async fn create_branch(
        &self,
        persona_ns: &str,
        name: &str,
        from_snapshot: Option<&str>,
    ) -> Result<MemoriaBranchInfo, MemoriaError>;

    async fn list_branches(
        &self,
        persona_ns: &str,
    ) -> Result<Vec<MemoriaBranchInfo>, MemoriaError>;

    async fn checkout_branch(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<(), MemoriaError>;

    async fn diff_branch(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<MemoriaDiffResult, MemoriaError>;

    async fn merge_branch(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<serde_json::Value, MemoriaError>;

    async fn run_governance(&self, persona_ns: &str) -> Result<serde_json::Value, MemoriaError>;
    async fn consolidate(&self, persona_ns: &str) -> Result<serde_json::Value, MemoriaError>;

    async fn delete_persona_history(&self, persona_ns: &str) -> Result<(), MemoriaError>;
}

pub fn make_memoria_health(
    status: HealthStatus,
    namespace: &str,
    detail: impl Into<String>,
) -> SubsystemHealth {
    let mut h = match status {
        HealthStatus::Healthy => SubsystemHealth::healthy(SubsystemKind::Memoria, detail),
        HealthStatus::Degraded => SubsystemHealth::degraded(SubsystemKind::Memoria, detail),
        HealthStatus::Unavailable => SubsystemHealth::unavailable(SubsystemKind::Memoria, detail),
        HealthStatus::Unverified => SubsystemHealth::unverified(SubsystemKind::Memoria, detail),
    };
    h.active_namespace = Some(namespace.to_string());
    h
}
