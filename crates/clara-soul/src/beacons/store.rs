use rusqlite::{params, OptionalExtension, TransactionBehavior};

use crate::memory::MemoryScope;
use crate::storage::SoulStore;

use super::{BeaconError, BeaconSourceRef, BeaconStore, RecallBeacon};

impl BeaconStore {
    /// Creates or updates a recall beacon after verifying its backing `source_refs` exist
    /// and are not forgotten or superseded.
    pub fn upsert_beacon(store: &mut SoulStore, beacon: &RecallBeacon) -> Result<(), BeaconError> {
        if beacon.id.trim().is_empty() {
            return Err(BeaconError::Rejected(
                "beacon id must be non-empty".into(),
            ));
        }
        if !beacon.priority.is_finite() || beacon.priority < 0.0 {
            return Err(BeaconError::Rejected(
                "beacon priority must be finite and non-negative".into(),
            ));
        }
        if beacon.source_refs.is_empty() {
            return Err(BeaconError::MissingSourceReference(
                "recall beacon must cite at least one source_ref".into(),
            ));
        }
        if beacon.title.trim().is_empty() || beacon.cue_text.trim().is_empty() {
            return Err(BeaconError::Rejected(
                "beacon title and cue_text must be non-empty".into(),
            ));
        }

        let scope_json = serde_json::to_string(&beacon.scope)
            .map_err(|e| BeaconError::Rejected(format!("invalid beacon scope: {e}")))?;
        let aliases_json = serde_json::to_string(&beacon.aliases).unwrap_or_else(|_| "[]".into());
        let refs_json = serde_json::to_string(&beacon.source_refs).unwrap_or_else(|_| "[]".into());
        let triggers_json =
            serde_json::to_string(&beacon.trigger_terms).unwrap_or_else(|_| "[]".into());

        let tx = store
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let beacon_forgotten: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM forget_manifest WHERE target_key = ?1)",
            params![beacon.id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        if beacon_forgotten {
            return Err(BeaconError::Rejected(format!(
                "beacon '{}' is in forget_manifest",
                beacon.id
            )));
        }

        // Verify EVERY source_ref is not in forget_manifest and has an active scope-compatible backing row.
        for sref in &beacon.source_refs {
            if Self::is_source_forgotten_conn(&tx, &sref.source_id)? {
                return Err(BeaconError::Rejected(format!(
                    "source '{}' is in forget_manifest",
                    sref.source_id
                )));
            }
            if !Self::has_active_source_row_conn(&tx, sref, &beacon.scope)? {
                return Err(BeaconError::MissingSourceReference(format!(
                    "missing or stale/scope-mismatched backing source '{}' for beacon '{}'",
                    sref.source_id, beacon.id
                )));
            }
        }

        tx.execute(
            "INSERT INTO recall_beacons(
                id, beacon_type, title, aliases_json, cue_text, scope, visibility,
                source_refs_json, trigger_terms_json, embedding_version, pinned, disabled,
                priority, last_activated_at, expires_at, verification_status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
             ON CONFLICT(id) DO UPDATE SET
               beacon_type = excluded.beacon_type,
               title = excluded.title,
               aliases_json = excluded.aliases_json,
               cue_text = excluded.cue_text,
               scope = excluded.scope,
               visibility = excluded.visibility,
               source_refs_json = excluded.source_refs_json,
               trigger_terms_json = excluded.trigger_terms_json,
               embedding_version = excluded.embedding_version,
               pinned = excluded.pinned,
               disabled = excluded.disabled,
               priority = excluded.priority,
               last_activated_at = excluded.last_activated_at,
               expires_at = excluded.expires_at,
               verification_status = excluded.verification_status",
            params![
                beacon.id,
                beacon.beacon_type,
                beacon.title,
                aliases_json,
                beacon.cue_text,
                scope_json,
                beacon.visibility,
                refs_json,
                triggers_json,
                beacon.embedding_version,
                if beacon.pinned { 1i64 } else { 0i64 },
                if beacon.disabled { 1i64 } else { 0i64 },
                beacon.priority,
                beacon.last_activated_at,
                beacon.expires_at,
                beacon.verification_status
            ],
        )?;
        tx.commit()?;
        Ok(())
    }

    fn is_source_forgotten_conn(
        conn: &rusqlite::Connection,
        source_id: &str,
    ) -> Result<bool, BeaconError> {
        let forgotten: bool = conn.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM forget_manifest f
                WHERE f.target_key = ?1
                   OR EXISTS (
                       SELECT 1 FROM memory_items m
                       WHERE (m.id = ?1 OR m.source_id = ?1)
                         AND (f.target_key = m.id OR f.target_key = m.source_id)
                   )
                   OR EXISTS (
                       SELECT 1 FROM documents d
                       WHERE d.doc_id = ?1
                         AND (f.target_key = d.doc_id OR f.target_key = d.source_path)
                   )
            )",
            params![source_id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        Ok(forgotten)
    }

    fn has_active_source_row_conn(
        conn: &rusqlite::Connection,
        sref: &BeaconSourceRef,
        beacon_scope: &MemoryScope,
    ) -> Result<bool, BeaconError> {
        let (scope_name, proj) = beacon_scope.scope_key();
        let mut stmt = conn.prepare(
            "SELECT source_revision, content_hash FROM memory_items
             WHERE (id = ?1 OR source_id = ?1)
               AND scope = ?2
               AND project = ?3
               AND superseded_by IS NULL
               AND visibility = 'visible'
               AND unavailable_at_source = 0",
        )?;
        let mem_matches = stmt
            .query_map(params![sref.source_id, scope_name, proj], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        for (rev, hash) in mem_matches {
            let rev_ok = sref.source_revision.is_empty() || rev == sref.source_revision;
            let hash_ok = sref.content_hash.is_empty() || hash == sref.content_hash;
            if rev_ok && hash_ok {
                return Ok(true);
            }
        }
        if matches!(
            beacon_scope,
            MemoryScope::Personal | MemoryScope::Operational | MemoryScope::Project(_)
        ) {
            let doc_row: Option<(i64, String)> = conn
                .query_row(
                    "SELECT current_version, sha256 FROM documents
                     WHERE doc_id = ?1 AND status = 'ok' AND available_at_source = 1",
                    params![sref.source_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            if let Some((ver, sha)) = doc_row {
                let rev_ok =
                    sref.source_revision.is_empty() || ver.to_string() == sref.source_revision;
                let hash_ok = sref.content_hash.is_empty() || sha == sref.content_hash;
                if rev_ok && hash_ok {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(super) fn is_beacon_backing_active(
        store: &SoulStore,
        beacon: &RecallBeacon,
    ) -> Result<bool, BeaconError> {
        if beacon.source_refs.is_empty() {
            return Ok(false);
        }
        let beacon_forgotten: bool = store.conn().query_row(
            "SELECT EXISTS(SELECT 1 FROM forget_manifest WHERE target_key = ?1)",
            params![beacon.id],
            |r| r.get::<_, i64>(0).map(|v| v == 1),
        )?;
        if beacon_forgotten {
            return Ok(false);
        }

        for sref in &beacon.source_refs {
            if Self::is_source_forgotten_conn(store.conn(), &sref.source_id)? {
                return Ok(false);
            }
            if !Self::has_active_source_row_conn(store.conn(), sref, &beacon.scope)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn set_pinned(store: &SoulStore, id: &str, pinned: bool) -> Result<(), BeaconError> {
        store.conn().execute(
            "UPDATE recall_beacons SET pinned = ?1 WHERE id = ?2",
            params![if pinned { 1i64 } else { 0i64 }, id],
        )?;
        Ok(())
    }

    pub fn set_disabled(store: &SoulStore, id: &str, disabled: bool) -> Result<(), BeaconError> {
        store.conn().execute(
            "UPDATE recall_beacons SET disabled = ?1 WHERE id = ?2",
            params![if disabled { 1i64 } else { 0i64 }, id],
        )?;
        Ok(())
    }

    /// Invalidates/disables beacons tied to a corrected, superseded, or forgotten `source_id`.
    pub fn invalidate_for_source(store: &SoulStore, source_id: &str) -> Result<usize, BeaconError> {
        let mut stmt = store
            .conn()
            .prepare("SELECT id, source_refs_json FROM recall_beacons")?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut changed = 0usize;
        for (id, refs_json) in rows {
            let Ok(refs) = serde_json::from_str::<Vec<BeaconSourceRef>>(&refs_json) else {
                continue;
            };
            if refs.iter().any(|r| r.source_id == source_id) {
                changed += store.conn().execute(
                    "UPDATE recall_beacons SET disabled = 1, verification_status = 'invalidated_source_changed'
                     WHERE id = ?1",
                    params![id],
                )?;
            }
        }
        Ok(changed)
    }

    pub fn list_beacons(store: &SoulStore) -> Result<Vec<RecallBeacon>, BeaconError> {
        let mut stmt = store.conn().prepare(
            "SELECT id, beacon_type, title, aliases_json, cue_text, scope, visibility,
                    source_refs_json, trigger_terms_json, embedding_version, pinned, disabled,
                    priority, last_activated_at, expires_at, verification_status
             FROM recall_beacons ORDER BY pinned DESC, priority DESC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                let aliases_s: String = r.get(3)?;
                let scope_s: String = r.get(5)?;
                let refs_s: String = r.get(7)?;
                let trig_s: String = r.get(8)?;
                Ok(RecallBeacon {
                    id: r.get(0)?,
                    beacon_type: r.get(1)?,
                    title: r.get(2)?,
                    aliases: serde_json::from_str(&aliases_s).unwrap_or_default(),
                    cue_text: r.get(4)?,
                    scope: serde_json::from_str(&scope_s).map_err(|e| {
                        rusqlite::Error::FromSqlConversionFailure(
                            5,
                            rusqlite::types::Type::Text,
                            Box::new(e),
                        )
                    })?,
                    visibility: r.get(6)?,
                    source_refs: serde_json::from_str(&refs_s).unwrap_or_default(),
                    trigger_terms: serde_json::from_str(&trig_s).unwrap_or_default(),
                    embedding_version: r.get(9)?,
                    pinned: r.get::<_, i64>(10)? == 1,
                    disabled: r.get::<_, i64>(11)? == 1,
                    priority: r.get(12)?,
                    last_activated_at: r.get(13)?,
                    expires_at: r.get(14)?,
                    verification_status: r.get(15)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}
