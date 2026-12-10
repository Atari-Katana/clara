use crate::core::state::{HealthStatus, SubsystemHealth, SubsystemKind};
use crate::memory::persona::PersonaMemoryNamespace;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum PalaceError {
    #[error("palace storage error: {0}")]
    Storage(String),
    #[error("palace MCP transport error: {0}")]
    Mcp(String),
    #[error("palace unavailable: {0}")]
    Unavailable(String),
    #[error("drawer not found: {0}")]
    NotFound(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PalaceRetrievalHit {
    pub drawer_id: String,
    pub wing: String,
    pub room: String,
    pub source_file: String,
    pub verbatim_content: String,
    pub filed_at: String,
    pub similarity: f64,
    pub cosine: f64,
    pub bm25: f64,
    pub retrieval_mode: String,
    pub is_shared_user_context: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PalaceDiaryEntry {
    pub drawer_id: String,
    pub session_id: String,
    pub topic: String,
    pub content: String,
    pub filed_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PalaceKnowledgeTriple {
    pub direction: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
    pub valid_from: Option<String>,
    pub valid_to: Option<String>,
    pub confidence: f64,
    pub current: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PalaceDrawerRecord {
    pub id: String,
    pub wing: String,
    pub room: String,
    pub content: String,
    pub source_file: String,
    pub added_by: String,
    pub filed_at: String,
    pub importance: f64,
}

#[async_trait]
pub trait PalaceExperienceStore: Send + Sync {
    async fn health_check(&self, ns: &PersonaMemoryNamespace) -> SubsystemHealth;

    async fn store_conversation_turn(
        &self,
        ns: &PersonaMemoryNamespace,
        session_id: &str,
        turn_index: usize,
        user_text: &str,
        assistant_text: &str,
        importance: f64,
    ) -> Result<String, PalaceError>;

    async fn store_memory_drawer(
        &self,
        ns: &PersonaMemoryNamespace,
        room: &str,
        source_file: &str,
        chunk_index: usize,
        content: &str,
        importance: f64,
    ) -> Result<String, PalaceError>;

    async fn store_shared_user_fact(
        &self,
        ns: &PersonaMemoryNamespace,
        source_file: &str,
        content: &str,
        importance: f64,
    ) -> Result<String, PalaceError>;

    async fn write_session_diary(
        &self,
        ns: &PersonaMemoryNamespace,
        session_id: &str,
        topic: &str,
        entry: &str,
        timestamp: DateTime<Utc>,
    ) -> Result<String, PalaceError>;

    async fn read_diaries(
        &self,
        ns: &PersonaMemoryNamespace,
        limit: usize,
    ) -> Result<Vec<PalaceDiaryEntry>, PalaceError>;

    async fn add_knowledge_triple(
        &self,
        ns: &PersonaMemoryNamespace,
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f64,
        source_drawer_id: Option<&str>,
    ) -> Result<(), PalaceError>;

    async fn query_knowledge_graph(
        &self,
        ns: &PersonaMemoryNamespace,
        entity: &str,
    ) -> Result<Vec<PalaceKnowledgeTriple>, PalaceError>;

    async fn retrieve_memories(
        &self,
        ns: &PersonaMemoryNamespace,
        query: &str,
        room_filter: Option<&str>,
        limit: usize,
        include_shared_user: bool,
    ) -> Result<Vec<PalaceRetrievalHit>, PalaceError>;

    async fn list_drawers(
        &self,
        ns: &PersonaMemoryNamespace,
        room_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PalaceDrawerRecord>, PalaceError>;

    async fn get_drawer_by_id(
        &self,
        ns: &PersonaMemoryNamespace,
        drawer_id: &str,
    ) -> Result<Option<PalaceDrawerRecord>, PalaceError>;

    async fn count_drawers(&self, ns: &PersonaMemoryNamespace) -> Result<i64, PalaceError>;

    async fn delete_persona_namespace(&self, persona_id: Uuid, ns: &PersonaMemoryNamespace) -> Result<(), PalaceError>;
}

pub fn make_palace_health(
    status: HealthStatus,
    namespace: &str,
    detail: impl Into<String>,
) -> SubsystemHealth {
    let mut h = match status {
        HealthStatus::Healthy => SubsystemHealth::healthy(SubsystemKind::Palace, detail),
        HealthStatus::Degraded => SubsystemHealth::degraded(SubsystemKind::Palace, detail),
        HealthStatus::Unavailable => SubsystemHealth::unavailable(SubsystemKind::Palace, detail),
        HealthStatus::Unverified => SubsystemHealth::unverified(SubsystemKind::Palace, detail),
    };
    h.active_namespace = Some(namespace.to_string());
    h
}
