use rusqlite::{params, OptionalExtension, TransactionBehavior};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::codec::{try_encode_record, CodecError};
use crate::storage::SoulStore;

use super::short_term::StoredTurn;
use super::{MemoryError, MAX_TURN_BYTES};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum SourceKind {
    UserAssertion,
    ImportedClaim,
    ToolObservation,
    ModelHypothesis,
    NvsrFiction,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::UserAssertion => "user_assertion",
            SourceKind::ImportedClaim => "imported_claim",
            SourceKind::ToolObservation => "tool_observation",
            SourceKind::ModelHypothesis => "model_hypothesis",
            SourceKind::NvsrFiction => "nvsr_fiction",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "user_assertion" => SourceKind::UserAssertion,
            "imported_claim" => SourceKind::ImportedClaim,
            "tool_observation" => SourceKind::ToolObservation,
            "nvsr_fiction" => SourceKind::NvsrFiction,
            _ => SourceKind::ModelHypothesis,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum MemoryScope {
    Personal,
    Project(String),
    Operational,
    NvsrFiction,
}

impl MemoryScope {
    pub fn scope_key(&self) -> (&'static str, String) {
        match self {
            MemoryScope::Personal => ("personal", String::new()),
            MemoryScope::Project(p) => ("project", p.clone()),
            MemoryScope::Operational => ("operational", String::new()),
            MemoryScope::NvsrFiction => ("nvsr_fiction", String::new()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryRecord {
    pub id: String,
    pub source_kind: SourceKind,
    pub source_id: String,
    pub source_revision: String,
    pub content_hash: String,
    pub scope: MemoryScope,
    pub observed_at: i64,
    pub valid_from: i64,
    pub valid_until: Option<i64>,
    pub verification_status: String,
    pub superseded_by: Option<String>,
    pub confidence_hint: f64,
    pub visibility: String,
    pub text_content: String,
    pub unavailable_at_source: bool,
}

impl MemoryRecord {
    pub fn compute_content_hash(text: &str) -> String {
        let d: [u8; 32] = Sha256::digest(text.as_bytes()).into();
        d.iter().map(|b| format!("{b:02x}")).collect()
    }
}

pub struct LongTermMemory;

impl LongTermMemory {
    /// Atomically persists a conversation turn (with LZ4 envelope) and an idempotent outbox job.
    pub fn record_turn_with_outbox(
        store: &mut SoulStore,
        turn: &StoredTurn,
        active_project: Option<&str>,
        outbox_kind: Option<(&str, &str, &str)>, // (idempotency_key, job_kind, payload_json)
        min_compress_bytes: usize,
        force_raw: bool,
    ) -> Result<(), MemoryError> {
        let _span = tracing::info_span!(
            target: "clara_soul::memory",
            "memory.record_turn_with_outbox",
            has_outbox = outbox_kind.is_some()
        )
        .entered();
        if turn.content.len() > MAX_TURN_BYTES {
            return Err(MemoryError::Codec(CodecError::Oversized {
                requested: turn.content.len(),
                limit: MAX_TURN_BYTES,
            }));
        }
        let now = SoulStore::now_secs();
        let (envelope, _) = try_encode_record(
            turn.seq.max(0) as u64,
            turn.seq.max(0) as u64,
            turn.content.as_bytes(),
            min_compress_bytes,
            force_raw,
        )?;
        let preview: String = turn.content.chars().take(120).collect();

        let tx = store
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute(
            "INSERT INTO sessions(session_id, created_at, updated_at, active_project)
             VALUES (?1, ?2, ?2, ?3)
             ON CONFLICT(session_id) DO UPDATE SET
               updated_at = excluded.updated_at,
               active_project = COALESCE(excluded.active_project, sessions.active_project)",
            params![turn.session_id, now, active_project],
        )?;
        tx.execute(
            "INSERT INTO turns(turn_id, session_id, request_id, seq, role, status, persona_revision, created_at, envelope, plain_preview)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(turn_id) DO UPDATE SET
               status = excluded.status,
               envelope = excluded.envelope,
               plain_preview = excluded.plain_preview",
            params![
                turn.turn_id,
                turn.session_id,
                turn.request_id,
                turn.seq,
                turn.role,
                turn.status.as_str(),
                turn.persona_revision,
                turn.created_at,
                envelope,
                preview
            ],
        )?;
        if let Some((idem_key, job_kind, payload_json)) = outbox_kind {
            tx.execute(
                "INSERT INTO learning_outbox(idempotency_key, job_kind, payload_json, status, created_at, updated_at)
                 VALUES (?1, ?2, ?3, 'pending', ?4, ?4)
                 ON CONFLICT(idempotency_key) DO NOTHING",
                params![idem_key, job_kind, payload_json, now],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Inserts a provenance-tracked memory item, enforcing `forget_manifest` and protecting
    /// explicit user corrections from being silently overridden by untrusted imported claims.
    pub fn upsert_item(
        store: &mut SoulStore,
        item: &MemoryRecord,
        min_compress_bytes: usize,
        force_raw: bool,
    ) -> Result<bool, MemoryError> {
        let tx = store
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let inserted = Self::upsert_item_in_tx(&tx, item, min_compress_bytes, force_raw)?;
        tx.commit()?;
        Ok(inserted)
    }

    fn upsert_item_in_tx(
        tx: &rusqlite::Transaction<'_>,
        item: &MemoryRecord,
        min_compress_bytes: usize,
        force_raw: bool,
    ) -> Result<bool, MemoryError> {
        if item.visibility != "visible" || item.superseded_by.is_some() {
            return Err(MemoryError::Rejected(
                "upsert_item requires visibility='visible' and superseded_by=None; use RetentionGovernor or record_correction".into(),
            ));
        }
        let forgotten: bool = tx.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM forget_manifest f
                WHERE f.target_key = ?1
                   OR f.target_key = ?2
                   OR EXISTS (
                       SELECT 1 FROM documents d
                       WHERE d.doc_id = ?2 AND (f.target_key = d.doc_id OR f.target_key = d.source_path)
                   )
            )",
            params![item.id, item.source_id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        if forgotten {
            return Ok(false);
        }

        let existing: Option<(String, Option<String>, String)> = tx
            .query_row(
                "SELECT source_kind, superseded_by, visibility FROM memory_items WHERE id = ?1",
                params![item.id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some((existing_kind, existing_superseded, existing_vis)) = existing {
            if existing_vis == "forgotten" || existing_superseded.is_some() {
                return Ok(false);
            }
            if item.source_kind != SourceKind::UserAssertion && existing_kind == "user_assertion" {
                return Ok(false);
            }
        }

        // Non-user claims must never override an active explicit user correction on the same source_id.
        if item.source_kind != SourceKind::UserAssertion {
            let has_user_correction: bool = tx.query_row(
                "SELECT EXISTS(
                    SELECT 1 FROM memory_items
                    WHERE source_id = ?1 AND source_kind = 'user_assertion'
                      AND superseded_by IS NULL AND visibility != 'forgotten'
                )",
                params![item.source_id],
                |r| r.get::<_, i64>(0).map(|v| v == 1),
            )?;
            if has_user_correction {
                return Ok(false);
            }
        }

        let (scope_name, project) = item.scope.scope_key();
        let (envelope, _) = try_encode_record(
            item.observed_at.max(0) as u64,
            1,
            item.text_content.as_bytes(),
            min_compress_bytes,
            force_raw,
        )?;
        tx.execute(
            "INSERT INTO memory_items(
                id, source_kind, source_id, source_revision, content_hash,
                scope, project, observed_at, valid_from, valid_until,
                verification_status, superseded_by, confidence_hint, visibility,
                text_content, envelope, unavailable_at_source
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
             ON CONFLICT(id) DO UPDATE SET
                source_kind = excluded.source_kind,
                source_id = excluded.source_id,
                source_revision = excluded.source_revision,
                content_hash = excluded.content_hash,
                scope = excluded.scope,
                project = excluded.project,
                observed_at = excluded.observed_at,
                valid_from = excluded.valid_from,
                valid_until = excluded.valid_until,
                verification_status = excluded.verification_status,
                superseded_by = excluded.superseded_by,
                confidence_hint = excluded.confidence_hint,
                visibility = excluded.visibility,
                text_content = excluded.text_content,
                envelope = excluded.envelope,
                unavailable_at_source = excluded.unavailable_at_source",
            params![
                item.id,
                item.source_kind.as_str(),
                item.source_id,
                item.source_revision,
                item.content_hash,
                scope_name,
                project,
                item.observed_at,
                item.valid_from,
                item.valid_until,
                item.verification_status,
                item.superseded_by,
                item.confidence_hint,
                item.visibility,
                item.text_content,
                envelope,
                if item.unavailable_at_source { 1i64 } else { 0i64 }
            ],
        )?;
        tx.execute("DELETE FROM memory_fts WHERE id = ?1", params![item.id])?;
        if item.visibility == "visible" && item.superseded_by.is_none() {
            tx.execute(
                "INSERT INTO memory_fts(id, text_content) VALUES (?1, ?2)",
                params![item.id, item.text_content],
            )?;
        }
        Ok(true)
    }

    /// Claims and executes pending learning-outbox jobs idempotently, returning processed count.
    pub fn drain_outbox(store: &mut SoulStore, limit: usize) -> Result<usize, MemoryError> {
        if limit == 0 {
            return Ok(0);
        }
        let mut processed = 0usize;
        let now = SoulStore::now_secs();
        let clamped_limit = usize::try_from(i64::try_from(limit).unwrap_or(i64::MAX)).unwrap_or(0);
        for _ in 0..clamped_limit {
            let tx = store
                .conn_mut()
                .transaction_with_behavior(TransactionBehavior::Immediate)?;
            let next_job: Option<(i64, String, String)> = tx
                .query_row(
                    "SELECT job_id, job_kind, payload_json FROM learning_outbox
                     WHERE status = 'pending'
                     ORDER BY job_id ASC LIMIT 1",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let Some((job_id, kind, payload)) = next_job else {
                tx.commit()?;
                break;
            };

            let outcome: Result<(), String> = match kind.as_str() {
                "extract_fact" => match serde_json::from_str::<MemoryRecord>(&payload) {
                    Ok(rec) => {
                        let _ = Self::upsert_item_in_tx(&tx, &rec, 64, false)?;
                        Ok(())
                    }
                    Err(e) => Err(format!("invalid MemoryRecord payload: {e}")),
                },
                other => Err(format!("unsupported outbox job_kind '{other}'")),
            };

            match outcome {
                Ok(()) => {
                    tx.execute(
                        "UPDATE learning_outbox
                         SET status = 'done', attempts = attempts + 1, last_error = NULL, updated_at = ?1
                         WHERE job_id = ?2",
                        params![now, job_id],
                    )?;
                    tx.commit()?;
                    processed += 1;
                }
                Err(err_msg) => {
                    tx.execute(
                        "UPDATE learning_outbox
                         SET status = 'failed', attempts = attempts + 1, last_error = ?1, updated_at = ?2
                         WHERE job_id = ?3",
                        params![err_msg, now, job_id],
                    )?;
                    tx.commit()?;
                }
            }
        }
        Ok(processed)
    }
}
