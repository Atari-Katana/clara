use rusqlite::{params, OptionalExtension, TransactionBehavior};

use crate::codec::try_encode_record;
use crate::storage::SoulStore;

use super::governor::disable_beacons_for_keys;
use super::long_term::{LongTermMemory, MemoryRecord, SourceKind};
use super::MemoryError;

impl LongTermMemory {
    /// Immediately supersedes `old_id` with an explicit user correction `corrected`.
    pub fn record_correction(
        store: &mut SoulStore,
        old_id: &str,
        corrected: &MemoryRecord,
    ) -> Result<(), MemoryError> {
        if old_id.trim().is_empty() || corrected.id.trim().is_empty() {
            return Err(MemoryError::Rejected(
                "record_correction requires non-empty old_id and corrected.id".into(),
            ));
        }
        if old_id == corrected.id {
            return Err(MemoryError::Rejected(format!(
                "record_correction cannot self-supersede '{old_id}'"
            )));
        }
        if corrected.visibility != "visible" || corrected.superseded_by.is_some() {
            return Err(MemoryError::Rejected(
                "record_correction requires corrected.visibility='visible' and superseded_by=None"
                    .into(),
            ));
        }

        let (scope_name, project) = corrected.scope.scope_key();
        let (envelope, _) = try_encode_record(
            corrected.observed_at.max(0) as u64,
            1,
            corrected.text_content.as_bytes(),
            64,
            false,
        )?;
        let tx = store
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let forgotten: bool = tx.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM forget_manifest
                WHERE target_key = ?1 OR target_key = ?2 OR target_key = ?3
            )",
            params![old_id, corrected.id, corrected.source_id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        if forgotten {
            return Err(MemoryError::RetentionDenied(
                "cannot record correction for forgotten item or source".into(),
            ));
        }

        let old_row: Option<(String, String, Option<String>)> = tx
            .query_row(
                "SELECT source_id, visibility, superseded_by FROM memory_items WHERE id = ?1",
                params![old_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        let Some((old_source_id, old_vis, old_superseded)) = old_row else {
            return Err(MemoryError::Rejected(format!(
                "cannot supersede missing memory item '{old_id}'"
            )));
        };
        if old_vis == "forgotten" {
            return Err(MemoryError::RetentionDenied(format!(
                "cannot supersede forgotten memory item '{old_id}'"
            )));
        }
        let old_source_forgotten: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM forget_manifest WHERE target_key = ?1)",
            params![old_source_id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        if old_source_forgotten {
            return Err(MemoryError::RetentionDenied(
                "cannot record correction for forgotten source".into(),
            ));
        }
        if let Some(ref prev_superseded) = old_superseded {
            if prev_superseded != &corrected.id {
                return Err(MemoryError::Rejected(format!(
                    "cannot supersede '{old_id}': already superseded by '{prev_superseded}'"
                )));
            }
        }

        let existing_corrected: Option<(Option<String>, String)> = tx
            .query_row(
                "SELECT superseded_by, visibility FROM memory_items WHERE id = ?1",
                params![corrected.id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((existing_superseded, existing_vis)) = existing_corrected {
            if existing_vis == "forgotten" {
                return Err(MemoryError::RetentionDenied(format!(
                    "cannot write correction into forgotten id '{}'",
                    corrected.id
                )));
            }
            if existing_superseded.is_some() {
                return Err(MemoryError::Rejected(format!(
                    "cannot overwrite already-superseded id '{}'",
                    corrected.id
                )));
            }
            if old_superseded.as_deref() != Some(corrected.id.as_str()) {
                return Err(MemoryError::Rejected(format!(
                    "cannot clobber unrelated active memory item '{}'",
                    corrected.id
                )));
            }
        }

        tx.execute(
            "UPDATE memory_items SET superseded_by = ?1, valid_until = ?2 WHERE id = ?3",
            params![corrected.id, corrected.valid_from, old_id],
        )?;
        tx.execute("DELETE FROM memory_fts WHERE id = ?1", params![old_id])?;
        tx.execute(
            "INSERT INTO memory_items(
                id, source_kind, source_id, source_revision, content_hash,
                scope, project, observed_at, valid_from, valid_until,
                verification_status, superseded_by, confidence_hint, visibility,
                text_content, envelope, unavailable_at_source
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, NULL, ?12, ?13, ?14, ?15, 0)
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
                superseded_by = NULL,
                confidence_hint = excluded.confidence_hint,
                visibility = excluded.visibility,
                text_content = excluded.text_content,
                envelope = excluded.envelope,
                unavailable_at_source = 0",
            params![
                corrected.id,
                SourceKind::UserAssertion.as_str(),
                corrected.source_id,
                corrected.source_revision,
                corrected.content_hash,
                scope_name,
                project,
                corrected.observed_at,
                corrected.valid_from,
                corrected.valid_until,
                corrected.verification_status,
                corrected.confidence_hint,
                corrected.visibility,
                corrected.text_content,
                envelope,
            ],
        )?;
        tx.execute(
            "DELETE FROM memory_fts WHERE id = ?1",
            params![corrected.id],
        )?;
        if corrected.visibility == "visible" {
            tx.execute(
                "INSERT INTO memory_fts(id, text_content) VALUES (?1, ?2)",
                params![corrected.id, corrected.text_content],
            )?;
        }
        disable_beacons_for_keys(
            &tx,
            &[old_id, old_source_id.as_str(), corrected.source_id.as_str()],
            None,
            Some("invalidated_source_changed"),
        )?;
        tx.commit()?;
        Ok(())
    }
}
