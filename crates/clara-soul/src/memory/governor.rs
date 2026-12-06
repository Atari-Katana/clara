use rusqlite::{params, TransactionBehavior};

use crate::storage::SoulStore;

use super::MemoryError;

/// Retention governor enforcing default-zero deletion and durable forget manifests.
#[derive(Debug, Clone, Default)]
pub struct RetentionGovernor {
    pub deletion_allowance: usize,
}

/// Disables any `recall_beacons` whose `id` or parsed `source_refs_json[*].source_id` matches `keys`.
pub(super) fn disable_beacons_for_keys(
    tx: &rusqlite::Transaction<'_>,
    keys: &[&str],
    visibility: Option<&str>,
    verification_status: Option<&str>,
) -> Result<(), MemoryError> {
    let mut stmt = tx.prepare("SELECT id, source_refs_json FROM recall_beacons")?;
    let rows: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<Result<Vec<_>, _>>()?;
    drop(stmt);

    for (beacon_id, refs_json) in rows {
        let id_matches = keys.iter().any(|k| *k == beacon_id);
        let matches = if id_matches {
            true
        } else if let Ok(serde_json::Value::Array(arr)) =
            serde_json::from_str::<serde_json::Value>(&refs_json)
        {
            arr.iter().any(|entry| {
                entry
                    .get("source_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|sid| keys.contains(&sid))
            })
        } else {
            false
        };
        if !matches {
            continue;
        }
        match (visibility, verification_status) {
            (Some(vis), Some(ver)) => {
                tx.execute(
                    "UPDATE recall_beacons SET disabled = 1, visibility = ?1, verification_status = ?2 WHERE id = ?3",
                    params![vis, ver, beacon_id],
                )?;
            }
            (Some(vis), None) => {
                tx.execute(
                    "UPDATE recall_beacons SET disabled = 1, visibility = ?1 WHERE id = ?2",
                    params![vis, beacon_id],
                )?;
            }
            (None, Some(ver)) => {
                tx.execute(
                    "UPDATE recall_beacons SET disabled = 1, verification_status = ?1 WHERE id = ?2",
                    params![ver, beacon_id],
                )?;
            }
            (None, None) => {
                tx.execute(
                    "UPDATE recall_beacons SET disabled = 1 WHERE id = ?1",
                    params![beacon_id],
                )?;
            }
        }
    }
    Ok(())
}

impl RetentionGovernor {
    pub fn forget_item(
        &self,
        store: &mut SoulStore,
        target_key: &str,
        scope: &str,
        reason: &str,
        authorized_by: &str,
    ) -> Result<(), MemoryError> {
        if self.deletion_allowance == 0 {
            return Err(MemoryError::RetentionDenied(
                "default deletion_allowance is 0; explicit scoped authorization is required".into(),
            ));
        }
        if target_key.trim().is_empty() {
            return Err(MemoryError::Rejected(
                "forget_item target_key must not be empty".into(),
            ));
        }
        let req_scope = scope.trim();
        if req_scope.is_empty() {
            return Err(MemoryError::RetentionDenied(
                "forget_item scope authorization must not be empty".into(),
            ));
        }
        let now = SoulStore::now_secs();
        let tx = store
            .conn_mut()
            .transaction_with_behavior(TransactionBehavior::Immediate)?;

        let existing_count: i64 = tx.query_row(
            "SELECT COUNT(*) FROM forget_manifest WHERE target_key != ?1",
            params![target_key],
            |r| r.get(0),
        )?;
        if (existing_count.max(0) as usize) >= self.deletion_allowance {
            return Err(MemoryError::RetentionDenied(format!(
                "deletion_allowance ({}) exhausted (already {} forgotten)",
                self.deletion_allowance, existing_count
            )));
        }

        // Resolve counterpart keys across documents and memory_items, and verify scope.
        let mut mem_ids_to_forget: Vec<String> = Vec::new();
        let mut beacon_keys: Vec<String> = vec![target_key.to_string()];
        let mut doc_ids_to_forget: Vec<String> = Vec::new();

        {
            let mut dstmt = tx.prepare(
                "SELECT doc_id, source_path FROM documents WHERE doc_id = ?1 OR source_path = ?1",
            )?;
            let doc_rows = dstmt
                .query_map(params![target_key], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            for (did, spath) in doc_rows {
                if !doc_ids_to_forget.contains(&did) {
                    doc_ids_to_forget.push(did.clone());
                }
                if !beacon_keys.contains(&did) {
                    beacon_keys.push(did);
                }
                if !beacon_keys.contains(&spath) {
                    beacon_keys.push(spath);
                }
            }
        }

        let scope_allows = |row_scope: &str, row_proj: &str| -> bool {
            if req_scope == "*" || req_scope == "all" {
                return true;
            }
            if let Some(proj) = req_scope.strip_prefix("project:") {
                return row_scope == "project" && row_proj == proj;
            }
            row_scope == req_scope
        };

        // Check memory_items matching target_key or any resolved doc_id.
        let mut lookup_keys = vec![target_key.to_string()];
        for did in &doc_ids_to_forget {
            if !lookup_keys.contains(did) {
                lookup_keys.push(did.clone());
            }
        }
        {
            let mut mstmt = tx.prepare(
                "SELECT id, source_id, scope, project FROM memory_items WHERE id = ?1 OR source_id = ?1",
            )?;
            for lkey in &lookup_keys {
                let mrows = mstmt
                    .query_map(params![lkey], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, String>(3)?,
                        ))
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                for (mid, msrc, mscope, mproj) in mrows {
                    if !scope_allows(&mscope, &mproj) {
                        return Err(MemoryError::RetentionDenied(format!(
                            "forget_item scope '{req_scope}' does not authorize forgetting item '{mid}' in scope '{mscope}'"
                        )));
                    }
                    if !mem_ids_to_forget.contains(&mid) {
                        mem_ids_to_forget.push(mid.clone());
                    }
                    if !beacon_keys.contains(&mid) {
                        beacon_keys.push(mid);
                    }
                    if lkey == target_key && !beacon_keys.contains(&msrc) {
                        beacon_keys.push(msrc);
                    }
                }
            }
        }

        tx.execute(
            "INSERT INTO forget_manifest(target_key, scope, reason, authorized_by, forgotten_at)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(target_key) DO UPDATE SET
               scope = excluded.scope,
               reason = excluded.reason,
               authorized_by = excluded.authorized_by,
               forgotten_at = excluded.forgotten_at",
            params![target_key, scope, reason, authorized_by, now],
        )?;
        for mid in &mem_ids_to_forget {
            tx.execute("DELETE FROM memory_fts WHERE id = ?1", params![mid])?;
            tx.execute(
                "UPDATE memory_items SET visibility = 'forgotten' WHERE id = ?1",
                params![mid],
            )?;
        }
        for did in &doc_ids_to_forget {
            tx.execute(
                "DELETE FROM doc_chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM document_chunks WHERE doc_id = ?1)",
                params![did],
            )?;
            tx.execute(
                "UPDATE documents SET available_at_source = 0, status = 'forgotten' WHERE doc_id = ?1",
                params![did],
            )?;
        }
        let key_refs: Vec<&str> = beacon_keys.iter().map(String::as_str).collect();
        disable_beacons_for_keys(&tx, &key_refs, Some("forgotten"), None)?;
        tx.commit()?;
        Ok(())
    }
}
