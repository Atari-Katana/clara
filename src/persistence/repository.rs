use crate::core::conversation::{ChatMessage, Conversation, ConversationStatus, MessageRole};
use crate::core::persona::{
    Persona, PersonaBhavaConfig, PersonaEmotionalConfig, PersonaMemoryPolicy,
    PersonaRelationshipConfig, PersonaValidationError, PersonaVoiceConfig,
};
use crate::core::state::MemoryActivityEntry;
use crate::persistence::migrations::{run_migrations, MigrationError};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::{Arc, Mutex};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum PersistenceError {
    #[error("migration error: {0}")]
    Migration(#[from] MigrationError),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("persona validation error: {0}")]
    Validation(#[from] PersonaValidationError),
    #[error("persona not found: {0}")]
    PersonaNotFound(Uuid),
    #[error("invalid UUID '{0}': {1}")]
    InvalidUuid(String, String),
    #[error("lock poisoned")]
    LockPoisoned,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncOpStatus {
    Pending,
    Retrying,
    Failed,
    Completed,
}

impl SyncOpStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Retrying => "retrying",
            Self::Failed => "failed",
            Self::Completed => "completed",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "pending" => Self::Pending,
            "retrying" => Self::Retrying,
            "failed" => Self::Failed,
            "completed" => Self::Completed,
            _ => Self::Pending,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingSyncOp {
    pub id: Uuid,
    pub idempotency_key: String,
    pub persona_id: Uuid,
    pub target_subsystem: String,
    pub op_type: String,
    pub payload_json: String,
    pub status: SyncOpStatus,
    pub retry_count: u32,
    pub max_retries: u32,
    pub next_retry_at: DateTime<Utc>,
    pub last_error: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalTransitionAuditRow {
    pub event_id: Uuid,
    pub persona_id: Uuid,
    pub session_id: String,
    pub timestamp: DateTime<Utc>,
    pub prev_state_ref: String,
    pub resulting_state_json: String,
    pub trigger_desc: String,
    pub classification: String,
    pub significance: f32,
    pub bhava_version: String,
    pub provenance: String,
    pub confidence: f32,
    pub palace_refs_json: String,
    pub memoria_id: Option<String>,
    pub sync_status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalExperienceRow {
    pub experience_id: Uuid,
    pub persona_id: Uuid,
    pub title: String,
    pub occurred_at: DateTime<Utc>,
    pub category: String,
    pub description: String,
    pub emotional_relevance: f32,
    pub palace_ref: String,
    pub memoria_ref: Option<String>,
    pub provenance_json: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PersonaDeletePolicy {
    PurgeAll,
    KeepExternalMemories,
}

pub trait PersonaStateRepository: Send + Sync {
    fn save_persona(&self, persona: &Persona) -> Result<(), PersistenceError>;
    fn get_persona(&self, id: Uuid) -> Result<Option<Persona>, PersistenceError>;
    fn list_personas(&self) -> Result<Vec<Persona>, PersistenceError>;
    fn set_active_persona(&self, id: Option<Uuid>) -> Result<(), PersistenceError>;
    fn get_active_persona(&self) -> Result<Option<Persona>, PersistenceError>;
    fn delete_persona(&self, id: Uuid) -> Result<bool, PersistenceError>;

    fn create_conversation(&self, conv: &Conversation) -> Result<(), PersistenceError>;
    fn update_conversation_status(
        &self,
        conversation_id: Uuid,
        status: ConversationStatus,
        ended_at: Option<DateTime<Utc>>,
    ) -> Result<(), PersistenceError>;
    fn list_conversations(&self, persona_id: Uuid) -> Result<Vec<Conversation>, PersistenceError>;
    fn find_interrupted_active_conversations(&self) -> Result<Vec<Conversation>, PersistenceError>;

    fn append_message(&self, msg: &ChatMessage) -> Result<(), PersistenceError>;
    fn list_messages(
        &self,
        conversation_id: Uuid,
        limit: usize,
    ) -> Result<Vec<ChatMessage>, PersistenceError>;

    fn record_transition_audit_and_enqueue(
        &self,
        audit: &EmotionalTransitionAuditRow,
        outbox_op: Option<&PendingSyncOp>,
    ) -> Result<(), PersistenceError>;
    fn list_transition_audits(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<EmotionalTransitionAuditRow>, PersistenceError>;
    fn mark_transition_synced(
        &self,
        event_id: Uuid,
        memoria_id: &str,
    ) -> Result<(), PersistenceError>;

    fn upsert_experience_and_enqueue(
        &self,
        exp: &LocalExperienceRow,
        outbox_op: Option<&PendingSyncOp>,
    ) -> Result<(), PersistenceError>;
    fn list_experiences(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<LocalExperienceRow>, PersistenceError>;
    fn update_experience_memoria_ref(
        &self,
        experience_id: Uuid,
        memoria_ref: &str,
    ) -> Result<(), PersistenceError>;

    fn enqueue_sync_op(&self, op: &PendingSyncOp) -> Result<bool, PersistenceError>;
    fn list_due_sync_ops(
        &self,
        persona_id: Option<Uuid>,
        now: DateTime<Utc>,
    ) -> Result<Vec<PendingSyncOp>, PersistenceError>;
    fn list_all_pending_sync_ops(
        &self,
        persona_id: Option<Uuid>,
    ) -> Result<Vec<PendingSyncOp>, PersistenceError>;
    fn mark_sync_op_completed(
        &self,
        idempotency_key: &str,
        subsystem: &str,
        remote_id: &str,
    ) -> Result<(), PersistenceError>;
    fn mark_sync_op_failed(
        &self,
        idempotency_key: &str,
        error: &str,
        next_retry_at: DateTime<Utc>,
    ) -> Result<(), PersistenceError>;
    fn has_idempotency_receipt(&self, idempotency_key: &str) -> Result<bool, PersistenceError>;

    fn log_activity(
        &self,
        persona_id: Uuid,
        subsystem: &str,
        action: &str,
        source_ref: &str,
        status: &str,
        detail: &str,
    ) -> Result<(), PersistenceError>;
    fn list_activity(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<MemoryActivityEntry>, PersistenceError>;

    fn sqlite_connection(&self) -> Arc<Mutex<Connection>>;
}

pub struct SqlitePersonaStateRepository {
    conn: Arc<Mutex<Connection>>,
}

impl SqlitePersonaStateRepository {
    pub fn open(path: &Path) -> Result<Self, PersistenceError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        run_migrations(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    pub fn open_in_memory() -> Result<Self, PersistenceError> {
        let conn = Connection::open_in_memory()?;
        run_migrations(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, PersistenceError> {
        self.conn.lock().map_err(|_| PersistenceError::LockPoisoned)
    }

    fn row_to_persona(row: &rusqlite::Row<'_>) -> Result<Persona, PersistenceError> {
        let id_str: String = row.get(0)?;
        let id = Uuid::parse_str(&id_str)
            .map_err(|e| PersistenceError::InvalidUuid(id_str.clone(), e.to_string()))?;
        let bhava_json: String = row.get(8)?;
        let emo_json: String = row.get(9)?;
        let rel_json: String = row.get(10)?;
        let mem_json: String = row.get(11)?;
        let voice_json: String = row.get(14)?;
        let created_str: String = row.get(17)?;
        let updated_str: String = row.get(18)?;
        let last_act_str: Option<String> = row.get(19)?;

        let bhava_config: PersonaBhavaConfig = serde_json::from_str(&bhava_json)?;
        let emotional_config: PersonaEmotionalConfig = serde_json::from_str(&emo_json)?;
        let relationship_config: PersonaRelationshipConfig = serde_json::from_str(&rel_json)?;
        let memory_policy: PersonaMemoryPolicy = serde_json::from_str(&mem_json)?;
        let voice_config: PersonaVoiceConfig = serde_json::from_str(&voice_json)?;

        Ok(Persona {
            id,
            display_name: row.get(1)?,
            description: row.get(2)?,
            avatar: row.get(3)?,
            background: row.get(4)?,
            system_prompt: row.get(5)?,
            persona_prompt: row.get(6)?,
            restrictions_prompt: row.get(7)?,
            bhava_config,
            emotional_config,
            relationship_config,
            memory_policy,
            palace_namespace: row.get(12)?,
            memoria_namespace: row.get(13)?,
            voice_config,
            config_version: row.get::<_, i64>(15)? as u64,
            is_active: row.get::<_, i64>(16)? != 0,
            created_at: parse_dt(&created_str),
            updated_at: parse_dt(&updated_str),
            last_activated_at: last_act_str.map(|s| parse_dt(&s)),
        })
    }

    fn row_to_sync_op(row: &rusqlite::Row<'_>) -> Result<PendingSyncOp, PersistenceError> {
        let id_str: String = row.get(0)?;
        let persona_str: String = row.get(2)?;
        let status_str: String = row.get(6)?;
        let next_retry_str: String = row.get(9)?;
        let created_str: String = row.get(11)?;
        let updated_str: String = row.get(12)?;
        Ok(PendingSyncOp {
            id: Uuid::parse_str(&id_str)
                .map_err(|e| PersistenceError::InvalidUuid(id_str, e.to_string()))?,
            idempotency_key: row.get(1)?,
            persona_id: Uuid::parse_str(&persona_str)
                .map_err(|e| PersistenceError::InvalidUuid(persona_str, e.to_string()))?,
            target_subsystem: row.get(3)?,
            op_type: row.get(4)?,
            payload_json: row.get(5)?,
            status: SyncOpStatus::parse(&status_str),
            retry_count: row.get::<_, i64>(7)? as u32,
            max_retries: row.get::<_, i64>(8)? as u32,
            next_retry_at: parse_dt(&next_retry_str),
            last_error: row.get(10)?,
            created_at: parse_dt(&created_str),
            updated_at: parse_dt(&updated_str),
        })
    }
}

impl PersonaStateRepository for SqlitePersonaStateRepository {
    fn save_persona(&self, persona: &Persona) -> Result<(), PersistenceError> {
        persona.validate()?;
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO personas (
                id, display_name, description, avatar, background,
                system_prompt, persona_prompt, restrictions_prompt,
                bhava_config_json, emotional_config_json, relationship_config_json,
                memory_policy_json, palace_namespace, memoria_namespace,
                voice_config_json, config_version, is_active,
                created_at, updated_at, last_activated_at
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20)
            ON CONFLICT(id) DO UPDATE SET
                display_name = excluded.display_name,
                description = excluded.description,
                avatar = excluded.avatar,
                background = excluded.background,
                system_prompt = excluded.system_prompt,
                persona_prompt = excluded.persona_prompt,
                restrictions_prompt = excluded.restrictions_prompt,
                bhava_config_json = excluded.bhava_config_json,
                emotional_config_json = excluded.emotional_config_json,
                relationship_config_json = excluded.relationship_config_json,
                memory_policy_json = excluded.memory_policy_json,
                palace_namespace = excluded.palace_namespace,
                memoria_namespace = excluded.memoria_namespace,
                voice_config_json = excluded.voice_config_json,
                config_version = excluded.config_version,
                is_active = excluded.is_active,
                updated_at = excluded.updated_at,
                last_activated_at = excluded.last_activated_at",
            params![
                persona.id.to_string(),
                persona.display_name,
                persona.description,
                persona.avatar,
                persona.background,
                persona.system_prompt,
                persona.persona_prompt,
                persona.restrictions_prompt,
                serde_json::to_string(&persona.bhava_config)?,
                serde_json::to_string(&persona.emotional_config)?,
                serde_json::to_string(&persona.relationship_config)?,
                serde_json::to_string(&persona.memory_policy)?,
                persona.palace_namespace,
                persona.memoria_namespace,
                serde_json::to_string(&persona.voice_config)?,
                persona.config_version as i64,
                if persona.is_active { 1 } else { 0 },
                persona.created_at.to_rfc3339(),
                persona.updated_at.to_rfc3339(),
                persona.last_activated_at.map(|t| t.to_rfc3339()),
            ],
        )?;
        Ok(())
    }

    fn get_persona(&self, id: Uuid) -> Result<Option<Persona>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, display_name, description, avatar, background,
                    system_prompt, persona_prompt, restrictions_prompt,
                    bhava_config_json, emotional_config_json, relationship_config_json,
                    memory_policy_json, palace_namespace, memoria_namespace,
                    voice_config_json, config_version, is_active,
                    created_at, updated_at, last_activated_at
             FROM personas WHERE id = ?1",
        )?;
        let mut rows = stmt.query(params![id.to_string()])?;
        if let Some(row) = rows.next()? {
            Ok(Some(Self::row_to_persona(row)?))
        } else {
            Ok(None)
        }
    }

    fn list_personas(&self) -> Result<Vec<Persona>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, display_name, description, avatar, background,
                    system_prompt, persona_prompt, restrictions_prompt,
                    bhava_config_json, emotional_config_json, relationship_config_json,
                    memory_policy_json, palace_namespace, memoria_namespace,
                    voice_config_json, config_version, is_active,
                    created_at, updated_at, last_activated_at
             FROM personas ORDER BY created_at ASC",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            out.push(Self::row_to_persona(row)?);
        }
        Ok(out)
    }

    fn set_active_persona(&self, id: Option<Uuid>) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute("UPDATE personas SET is_active = 0", [])?;
        if let Some(pid) = id {
            let now = Utc::now().to_rfc3339();
            let updated = tx.execute(
                "UPDATE personas SET is_active = 1, last_activated_at = ?2, updated_at = ?2 WHERE id = ?1",
                params![pid.to_string(), now],
            )?;
            if updated == 0 {
                return Err(PersistenceError::PersonaNotFound(pid));
            }
        }
        tx.commit()?;
        Ok(())
    }

    fn get_active_persona(&self) -> Result<Option<Persona>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, display_name, description, avatar, background,
                    system_prompt, persona_prompt, restrictions_prompt,
                    bhava_config_json, emotional_config_json, relationship_config_json,
                    memory_policy_json, palace_namespace, memoria_namespace,
                    voice_config_json, config_version, is_active,
                    created_at, updated_at, last_activated_at
             FROM personas WHERE is_active = 1 LIMIT 1",
        )?;
        let mut rows = stmt.query([])?;
        if let Some(row) = rows.next()? {
            Ok(Some(Self::row_to_persona(row)?))
        } else {
            Ok(None)
        }
    }

    fn delete_persona(&self, id: Uuid) -> Result<bool, PersistenceError> {
        let conn = self.lock_conn()?;
        let pid = id.to_string();
        let tx = conn.unchecked_transaction()?;
        for table in [
            "bhava_profiles",
            "bhava_emotional_states",
            "bhava_mood_histories",
            "bhava_relationships",
            "bhava_spirits",
            "bhava_growth_ledgers",
        ] {
            tx.execute(&format!("DELETE FROM {table} WHERE id = ?1"), params![pid])?;
        }
        tx.execute(
            "DELETE FROM bhava_mood_snapshots WHERE persona_id = ?1",
            params![pid],
        )?;
        tx.execute(
            "DELETE FROM pending_sync_ops WHERE persona_id = ?1",
            params![pid],
        )?;
        tx.execute(
            "DELETE FROM emotional_transition_audit WHERE persona_id = ?1",
            params![pid],
        )?;
        tx.execute(
            "DELETE FROM local_experience_index WHERE persona_id = ?1",
            params![pid],
        )?;
        tx.execute(
            "DELETE FROM memory_activity_log WHERE persona_id = ?1",
            params![pid],
        )?;
        let deleted = tx.execute("DELETE FROM personas WHERE id = ?1", params![pid])?;
        tx.commit()?;
        Ok(deleted > 0)
    }

    fn create_conversation(&self, conv: &Conversation) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO conversations (id, persona_id, session_id, title, status, started_at, ended_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                conv.id.to_string(),
                conv.persona_id.to_string(),
                conv.session_id,
                conv.title,
                conv.status.as_str(),
                conv.started_at.to_rfc3339(),
                conv.ended_at.map(|t| t.to_rfc3339()),
            ],
        )?;
        Ok(())
    }

    fn update_conversation_status(
        &self,
        conversation_id: Uuid,
        status: ConversationStatus,
        ended_at: Option<DateTime<Utc>>,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE conversations SET status = ?2, ended_at = ?3 WHERE id = ?1",
            params![
                conversation_id.to_string(),
                status.as_str(),
                ended_at.map(|t| t.to_rfc3339()),
            ],
        )?;
        Ok(())
    }

    fn list_conversations(&self, persona_id: Uuid) -> Result<Vec<Conversation>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, persona_id, session_id, title, status, started_at, ended_at
             FROM conversations WHERE persona_id = ?1 ORDER BY started_at DESC",
        )?;
        let mut rows = stmt.query(params![persona_id.to_string()])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let id_s: String = row.get(0)?;
            let pid_s: String = row.get(1)?;
            let status_s: String = row.get(4)?;
            let started_s: String = row.get(5)?;
            let ended_s: Option<String> = row.get(6)?;
            out.push(Conversation {
                id: Uuid::parse_str(&id_s)
                    .map_err(|e| PersistenceError::InvalidUuid(id_s, e.to_string()))?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                session_id: row.get(2)?,
                title: row.get(3)?,
                status: ConversationStatus::parse(&status_s),
                started_at: parse_dt(&started_s),
                ended_at: ended_s.map(|s| parse_dt(&s)),
            });
        }
        Ok(out)
    }

    fn find_interrupted_active_conversations(&self) -> Result<Vec<Conversation>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, persona_id, session_id, title, status, started_at, ended_at
             FROM conversations WHERE status = 'active'",
        )?;
        let mut rows = stmt.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let id_s: String = row.get(0)?;
            let pid_s: String = row.get(1)?;
            let started_s: String = row.get(5)?;
            let ended_s: Option<String> = row.get(6)?;
            out.push(Conversation {
                id: Uuid::parse_str(&id_s)
                    .map_err(|e| PersistenceError::InvalidUuid(id_s, e.to_string()))?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                session_id: row.get(2)?,
                title: row.get(3)?,
                status: ConversationStatus::Active,
                started_at: parse_dt(&started_s),
                ended_at: ended_s.map(|s| parse_dt(&s)),
            });
        }
        Ok(out)
    }

    fn append_message(&self, msg: &ChatMessage) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO conversation_messages
             (id, conversation_id, persona_id, role, content, emotional_snapshot_json, palace_ref, memoria_ref, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                msg.id.to_string(),
                msg.conversation_id.to_string(),
                msg.persona_id.to_string(),
                msg.role.as_str(),
                msg.content,
                msg.emotional_snapshot_json,
                msg.palace_ref,
                msg.memoria_ref,
                msg.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    fn list_messages(
        &self,
        conversation_id: Uuid,
        limit: usize,
    ) -> Result<Vec<ChatMessage>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, conversation_id, persona_id, role, content, emotional_snapshot_json, palace_ref, memoria_ref, created_at
             FROM conversation_messages
             WHERE conversation_id = ?1
             ORDER BY created_at ASC
             LIMIT ?2",
        )?;
        let mut rows = stmt.query(params![conversation_id.to_string(), limit as i64])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let id_s: String = row.get(0)?;
            let cid_s: String = row.get(1)?;
            let pid_s: String = row.get(2)?;
            let role_s: String = row.get(3)?;
            let created_s: String = row.get(8)?;
            out.push(ChatMessage {
                id: Uuid::parse_str(&id_s)
                    .map_err(|e| PersistenceError::InvalidUuid(id_s, e.to_string()))?,
                conversation_id: Uuid::parse_str(&cid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(cid_s, e.to_string()))?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                role: MessageRole::parse(&role_s).unwrap_or(MessageRole::User),
                content: row.get(4)?,
                emotional_snapshot_json: row.get(5)?,
                palace_ref: row.get(6)?,
                memoria_ref: row.get(7)?,
                created_at: parse_dt(&created_s),
            });
        }
        Ok(out)
    }

    fn record_transition_audit_and_enqueue(
        &self,
        audit: &EmotionalTransitionAuditRow,
        outbox_op: Option<&PendingSyncOp>,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO emotional_transition_audit
             (event_id, persona_id, session_id, timestamp, prev_state_ref, resulting_state_json,
              trigger_desc, classification, significance, bhava_version, provenance, confidence,
              palace_refs_json, memoria_id, sync_status)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
            params![
                audit.event_id.to_string(),
                audit.persona_id.to_string(),
                audit.session_id,
                audit.timestamp.to_rfc3339(),
                audit.prev_state_ref,
                audit.resulting_state_json,
                audit.trigger_desc,
                audit.classification,
                audit.significance as f64,
                audit.bhava_version,
                audit.provenance,
                audit.confidence as f64,
                audit.palace_refs_json,
                audit.memoria_id,
                audit.sync_status,
            ],
        )?;
        if let Some(op) = outbox_op {
            tx.execute(
                "INSERT OR IGNORE INTO pending_sync_ops
                 (id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                  status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
                params![
                    op.id.to_string(),
                    op.idempotency_key,
                    op.persona_id.to_string(),
                    op.target_subsystem,
                    op.op_type,
                    op.payload_json,
                    op.status.as_str(),
                    op.retry_count as i64,
                    op.max_retries as i64,
                    op.next_retry_at.to_rfc3339(),
                    op.last_error,
                    op.created_at.to_rfc3339(),
                    op.updated_at.to_rfc3339(),
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn list_transition_audits(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<EmotionalTransitionAuditRow>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT event_id, persona_id, session_id, timestamp, prev_state_ref, resulting_state_json,
                    trigger_desc, classification, significance, bhava_version, provenance, confidence,
                    palace_refs_json, memoria_id, sync_status
             FROM emotional_transition_audit
             WHERE persona_id = ?1
             ORDER BY timestamp DESC
             LIMIT ?2",
        )?;
        let mut rows = stmt.query(params![persona_id.to_string(), limit as i64])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let eid_s: String = row.get(0)?;
            let pid_s: String = row.get(1)?;
            let ts_s: String = row.get(3)?;
            out.push(EmotionalTransitionAuditRow {
                event_id: Uuid::parse_str(&eid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(eid_s, e.to_string()))?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                session_id: row.get(2)?,
                timestamp: parse_dt(&ts_s),
                prev_state_ref: row.get(4)?,
                resulting_state_json: row.get(5)?,
                trigger_desc: row.get(6)?,
                classification: row.get(7)?,
                significance: row.get::<_, f64>(8)? as f32,
                bhava_version: row.get(9)?,
                provenance: row.get(10)?,
                confidence: row.get::<_, f64>(11)? as f32,
                palace_refs_json: row.get(12)?,
                memoria_id: row.get(13)?,
                sync_status: row.get(14)?,
            });
        }
        Ok(out)
    }

    fn mark_transition_synced(
        &self,
        event_id: Uuid,
        memoria_id: &str,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE emotional_transition_audit SET memoria_id = ?2, sync_status = 'synced' WHERE event_id = ?1",
            params![event_id.to_string(), memoria_id],
        )?;
        Ok(())
    }

    fn upsert_experience_and_enqueue(
        &self,
        exp: &LocalExperienceRow,
        outbox_op: Option<&PendingSyncOp>,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "INSERT OR REPLACE INTO local_experience_index
             (experience_id, persona_id, title, occurred_at, category, description,
              emotional_relevance, palace_ref, memoria_ref, provenance_json)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)",
            params![
                exp.experience_id.to_string(),
                exp.persona_id.to_string(),
                exp.title,
                exp.occurred_at.to_rfc3339(),
                exp.category,
                exp.description,
                exp.emotional_relevance as f64,
                exp.palace_ref,
                exp.memoria_ref,
                exp.provenance_json,
            ],
        )?;
        if let Some(op) = outbox_op {
            tx.execute(
                "INSERT OR IGNORE INTO pending_sync_ops
                 (id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                  status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
                params![
                    op.id.to_string(),
                    op.idempotency_key,
                    op.persona_id.to_string(),
                    op.target_subsystem,
                    op.op_type,
                    op.payload_json,
                    op.status.as_str(),
                    op.retry_count as i64,
                    op.max_retries as i64,
                    op.next_retry_at.to_rfc3339(),
                    op.last_error,
                    op.created_at.to_rfc3339(),
                    op.updated_at.to_rfc3339(),
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    fn list_experiences(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<LocalExperienceRow>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT experience_id, persona_id, title, occurred_at, category, description,
                    emotional_relevance, palace_ref, memoria_ref, provenance_json
             FROM local_experience_index
             WHERE persona_id = ?1
             ORDER BY occurred_at DESC
             LIMIT ?2",
        )?;
        let mut rows = stmt.query(params![persona_id.to_string(), limit as i64])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let eid_s: String = row.get(0)?;
            let pid_s: String = row.get(1)?;
            let ts_s: String = row.get(3)?;
            out.push(LocalExperienceRow {
                experience_id: Uuid::parse_str(&eid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(eid_s, e.to_string()))?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                title: row.get(2)?,
                occurred_at: parse_dt(&ts_s),
                category: row.get(4)?,
                description: row.get(5)?,
                emotional_relevance: row.get::<_, f64>(6)? as f32,
                palace_ref: row.get(7)?,
                memoria_ref: row.get(8)?,
                provenance_json: row.get(9)?,
            });
        }
        Ok(out)
    }

    fn update_experience_memoria_ref(
        &self,
        experience_id: Uuid,
        memoria_ref: &str,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE local_experience_index SET memoria_ref = ?2 WHERE experience_id = ?1",
            params![experience_id.to_string(), memoria_ref],
        )?;
        Ok(())
    }

    fn enqueue_sync_op(&self, op: &PendingSyncOp) -> Result<bool, PersistenceError> {
        let conn = self.lock_conn()?;
        let exists: Option<String> = conn
            .query_row(
                "SELECT idempotency_key FROM idempotency_receipts WHERE idempotency_key = ?1",
                params![op.idempotency_key],
                |r| r.get(0),
            )
            .optional()?;
        if exists.is_some() {
            return Ok(false);
        }
        let rows = conn.execute(
            "INSERT OR IGNORE INTO pending_sync_ops
             (id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
              status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                op.id.to_string(),
                op.idempotency_key,
                op.persona_id.to_string(),
                op.target_subsystem,
                op.op_type,
                op.payload_json,
                op.status.as_str(),
                op.retry_count as i64,
                op.max_retries as i64,
                op.next_retry_at.to_rfc3339(),
                op.last_error,
                op.created_at.to_rfc3339(),
                op.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(rows > 0)
    }

    fn list_due_sync_ops(
        &self,
        persona_id: Option<Uuid>,
        now: DateTime<Utc>,
    ) -> Result<Vec<PendingSyncOp>, PersistenceError> {
        let conn = self.lock_conn()?;
        let now_s = now.to_rfc3339();
        let mut out = Vec::new();
        if let Some(pid) = persona_id {
            let mut stmt = conn.prepare(
                "SELECT id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                        status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at
                 FROM pending_sync_ops
                 WHERE persona_id = ?1 AND status IN ('pending', 'retrying') AND next_retry_at <= ?2
                 ORDER BY created_at ASC",
            )?;
            let mut rows = stmt.query(params![pid.to_string(), now_s])?;
            while let Some(row) = rows.next()? {
                out.push(Self::row_to_sync_op(row)?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                        status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at
                 FROM pending_sync_ops
                 WHERE status IN ('pending', 'retrying') AND next_retry_at <= ?1
                 ORDER BY created_at ASC",
            )?;
            let mut rows = stmt.query(params![now_s])?;
            while let Some(row) = rows.next()? {
                out.push(Self::row_to_sync_op(row)?);
            }
        }
        Ok(out)
    }

    fn list_all_pending_sync_ops(
        &self,
        persona_id: Option<Uuid>,
    ) -> Result<Vec<PendingSyncOp>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut out = Vec::new();
        if let Some(pid) = persona_id {
            let mut stmt = conn.prepare(
                "SELECT id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                        status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at
                 FROM pending_sync_ops
                 WHERE persona_id = ?1 AND status != 'completed'
                 ORDER BY created_at ASC",
            )?;
            let mut rows = stmt.query(params![pid.to_string()])?;
            while let Some(row) = rows.next()? {
                out.push(Self::row_to_sync_op(row)?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, idempotency_key, persona_id, target_subsystem, op_type, payload_json,
                        status, retry_count, max_retries, next_retry_at, last_error, created_at, updated_at
                 FROM pending_sync_ops
                 WHERE status != 'completed'
                 ORDER BY created_at ASC",
            )?;
            let mut rows = stmt.query([])?;
            while let Some(row) = rows.next()? {
                out.push(Self::row_to_sync_op(row)?);
            }
        }
        Ok(out)
    }

    fn mark_sync_op_completed(
        &self,
        idempotency_key: &str,
        subsystem: &str,
        remote_id: &str,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        let now = Utc::now().to_rfc3339();
        let tx = conn.unchecked_transaction()?;
        tx.execute(
            "UPDATE pending_sync_ops SET status = 'completed', updated_at = ?2, last_error = NULL
             WHERE idempotency_key = ?1",
            params![idempotency_key, now],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO idempotency_receipts (idempotency_key, target_subsystem, remote_id, completed_at)
             VALUES (?1, ?2, ?3, ?4)",
            params![idempotency_key, subsystem, remote_id, now],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn mark_sync_op_failed(
        &self,
        idempotency_key: &str,
        error: &str,
        next_retry_at: DateTime<Utc>,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE pending_sync_ops
             SET retry_count = retry_count + 1,
                 status = CASE WHEN retry_count + 1 >= max_retries THEN 'failed' ELSE 'retrying' END,
                 last_error = ?2,
                 next_retry_at = ?3,
                 updated_at = ?4
             WHERE idempotency_key = ?1",
            params![idempotency_key, error, next_retry_at.to_rfc3339(), now],
        )?;
        Ok(())
    }

    fn has_idempotency_receipt(&self, idempotency_key: &str) -> Result<bool, PersistenceError> {
        let conn = self.lock_conn()?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM idempotency_receipts WHERE idempotency_key = ?1",
            params![idempotency_key],
            |r| r.get(0),
        )?;
        Ok(count > 0)
    }

    fn log_activity(
        &self,
        persona_id: Uuid,
        subsystem: &str,
        action: &str,
        source_ref: &str,
        status: &str,
        detail: &str,
    ) -> Result<(), PersistenceError> {
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO memory_activity_log (persona_id, subsystem, action, source_ref, status, detail, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                persona_id.to_string(),
                subsystem,
                action,
                source_ref,
                status,
                detail,
                Utc::now().to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    fn list_activity(
        &self,
        persona_id: Uuid,
        limit: usize,
    ) -> Result<Vec<MemoryActivityEntry>, PersistenceError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, persona_id, subsystem, action, source_ref, status, detail, created_at
             FROM memory_activity_log
             WHERE persona_id = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let mut rows = stmt.query(params![persona_id.to_string(), limit as i64])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let pid_s: String = row.get(1)?;
            let ts_s: String = row.get(7)?;
            out.push(MemoryActivityEntry {
                id: row.get(0)?,
                persona_id: Uuid::parse_str(&pid_s)
                    .map_err(|e| PersistenceError::InvalidUuid(pid_s, e.to_string()))?,
                subsystem: row.get(2)?,
                action: row.get(3)?,
                source_ref: row.get(4)?,
                status: row.get(5)?,
                detail: row.get(6)?,
                created_at: parse_dt(&ts_s),
            });
        }
        Ok(out)
    }

    fn sqlite_connection(&self) -> Arc<Mutex<Connection>> {
        Arc::clone(&self.conn)
    }
}

fn parse_dt(s: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}
