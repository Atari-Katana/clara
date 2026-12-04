//! Compact, source-backed context recall cues (`RecallBeacon`).
//!
//! Note: These are durable application-layer retrieval cues compatible with Clara's existing
//! models, not internal transformer activation compression.

use std::collections::{HashMap, HashSet};

use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::memory::{estimate_tokens, ContextCandidate, MemoryScope};
use crate::storage::{SoulStore, StorageError};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BeaconSourceRef {
    pub source_id: String,
    pub source_revision: String,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RecallBeacon {
    pub id: String,
    pub beacon_type: String,
    pub title: String,
    pub aliases: Vec<String>,
    pub cue_text: String,
    pub scope: MemoryScope,
    pub visibility: String,
    pub source_refs: Vec<BeaconSourceRef>,
    pub trigger_terms: Vec<String>,
    pub embedding_version: Option<String>,
    pub pinned: bool,
    pub disabled: bool,
    pub priority: f64,
    pub last_activated_at: i64,
    pub expires_at: Option<i64>,
    pub verification_status: String,
}

#[derive(Debug)]
pub enum BeaconError {
    Storage(StorageError),
    MissingSourceReference(String),
    Rejected(String),
}

impl std::fmt::Display for BeaconError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BeaconError::Storage(e) => write!(f, "beacon storage error: {e}"),
            BeaconError::MissingSourceReference(msg) => {
                write!(f, "beacon missing valid backing source reference: {msg}")
            }
            BeaconError::Rejected(msg) => write!(f, "beacon rejected: {msg}"),
        }
    }
}

impl std::error::Error for BeaconError {}

impl From<StorageError> for BeaconError {
    fn from(value: StorageError) -> Self {
        BeaconError::Storage(value)
    }
}

impl From<rusqlite::Error> for BeaconError {
    fn from(value: rusqlite::Error) -> Self {
        BeaconError::Storage(StorageError::Sql(value))
    }
}

pub struct BeaconStore;

impl BeaconStore {
    /// Creates or updates a recall beacon after verifying its backing `source_refs` exist
    /// and are not forgotten or superseded.
    pub fn upsert_beacon(store: &mut SoulStore, beacon: &RecallBeacon) -> Result<(), BeaconError> {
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

        // Verify at least one source_ref exists in authoritative memory_items or documents
        // and none are in forget_manifest.
        let mut verified_backing = false;
        for sref in &beacon.source_refs {
            let forgotten: bool = store.conn().query_row(
                "SELECT EXISTS(SELECT 1 FROM forget_manifest WHERE target_key = ?1)",
                params![sref.source_id],
                |r| r.get::<_, i64>(0).map(|v| v == 1),
            )?;
            if forgotten {
                return Err(BeaconError::Rejected(format!(
                    "source '{}' is in forget_manifest",
                    sref.source_id
                )));
            }
            let in_mem: bool = store.conn().query_row(
                "SELECT EXISTS(
                    SELECT 1 FROM memory_items
                    WHERE (id = ?1 OR source_id = ?1)
                      AND superseded_by IS NULL AND visibility = 'visible'
                )",
                params![sref.source_id],
                |r| r.get::<_, i64>(0).map(|v| v == 1),
            )?;
            let in_docs: bool = store.conn().query_row(
                "SELECT EXISTS(SELECT 1 FROM documents WHERE doc_id = ?1 AND status = 'ok')",
                params![sref.source_id],
                |r| r.get::<_, i64>(0).map(|v| v == 1),
            )?;
            if in_mem || in_docs {
                verified_backing = true;
            }
        }
        if !verified_backing {
            return Err(BeaconError::MissingSourceReference(format!(
                "no active backing memory or document found for beacon '{}'",
                beacon.id
            )));
        }

        let scope_json = serde_json::to_string(&beacon.scope).unwrap_or_else(|_| "\"Personal\"".into());
        let aliases_json = serde_json::to_string(&beacon.aliases).unwrap_or_else(|_| "[]".into());
        let refs_json = serde_json::to_string(&beacon.source_refs).unwrap_or_else(|_| "[]".into());
        let triggers_json =
            serde_json::to_string(&beacon.trigger_terms).unwrap_or_else(|_| "[]".into());

        store.conn().execute(
            "INSERT INTO recall_beacons(
                id, beacon_type, title, aliases_json, cue_text, scope, visibility,
                source_refs_json, trigger_terms_json, embedding_version, pinned, disabled,
                priority, last_activated_at, expires_at, verification_status
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)
             ON CONFLICT(id) DO UPDATE SET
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
        Ok(())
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
        let changed = store.conn().execute(
            "UPDATE recall_beacons SET disabled = 1, verification_status = 'invalidated_source_changed'
             WHERE source_refs_json LIKE ?1",
            params![format!("%{source_id}%")],
        )?;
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
                    scope: serde_json::from_str(&scope_s).unwrap_or(MemoryScope::Personal),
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

    /// Selects bounded, scope-safe recall beacons and expands up to `max_expansion_depth`
    /// with an explicit visited cycle guard.
    pub fn select_beacons(
        store: &SoulStore,
        query: &str,
        allowed_scopes: &[MemoryScope],
        max_selected: usize,
        max_total_tokens: usize,
        max_expansion_depth: usize,
    ) -> Result<Vec<ContextCandidate>, BeaconError> {
        if max_selected == 0 || max_total_tokens == 0 {
            return Ok(Vec::new());
        }
        let now = SoulStore::now_secs();
        let query_lower = query.to_lowercase();
        let query_terms: Vec<String> = query_lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 2)
            .map(|w| w.to_string())
            .collect();

        let all = Self::list_beacons(store)?;
        let mut by_id: HashMap<String, RecallBeacon> = HashMap::new();
        let mut scored: Vec<(f64, RecallBeacon)> = Vec::new();

        for b in all {
            if b.disabled || b.visibility != "visible" {
                continue;
            }
            if !allowed_scopes.contains(&b.scope) {
                continue;
            }
            // Ensure backing source is not forgotten.
            let mut active_source = false;
            for sref in &b.source_refs {
                let forgotten: bool = store.conn().query_row(
                    "SELECT EXISTS(SELECT 1 FROM forget_manifest WHERE target_key = ?1)",
                    params![sref.source_id],
                    |r| r.get::<_, i64>(0).map(|v| v == 1),
                )?;
                if !forgotten {
                    active_source = true;
                }
            }
            if !active_source {
                continue;
            }

            let mut hits = 0usize;
            for term in &query_terms {
                let in_title = b.title.to_lowercase().contains(term);
                let in_alias = b.aliases.iter().any(|a| a.to_lowercase().contains(term));
                let in_trig = b.trigger_terms.iter().any(|t| t.to_lowercase().contains(term));
                let in_cue = b.cue_text.to_lowercase().contains(term);
                if in_title || in_alias || in_trig || in_cue {
                    hits += 1;
                }
            }
            if hits == 0 && !b.pinned {
                continue;
            }

            let expiry_factor = match b.expires_at {
                Some(exp) if exp < now => 0.25,
                _ => 1.0,
            };
            let pin_bonus = if b.pinned { 2.0 } else { 0.0 };
            let score = ((hits as f64) + pin_bonus) * b.priority * expiry_factor;
            by_id.insert(b.id.clone(), b.clone());
            scored.push((score, b));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut selected = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        let mut per_source: HashMap<String, usize> = HashMap::new();
        let mut tokens_used = 0usize;

        for (_, beacon) in scored {
            if selected.len() >= max_selected {
                break;
            }
            let mut frontier = vec![(beacon.id.clone(), 0usize)];
            while let Some((curr_id, depth)) = frontier.pop() {
                if selected.len() >= max_selected || visited.contains(&curr_id) {
                    continue;
                }
                visited.insert(curr_id.clone());
                let Some(b) = by_id.get(&curr_id) else {
                    continue;
                };
                let primary_src = b
                    .source_refs
                    .first()
                    .map(|r| r.source_id.clone())
                    .unwrap_or_else(|| b.id.clone());
                let src_cnt = per_source.entry(primary_src).or_insert(0);
                if *src_cnt >= 2 {
                    continue;
                }
                let text = format!("{}: {}", b.title, b.cue_text);
                let tok = estimate_tokens(&text);
                if tokens_used + tok > max_total_tokens {
                    continue;
                }
                *src_cnt += 1;
                tokens_used += tok;
                let rev = b
                    .source_refs
                    .first()
                    .map(|r| r.source_revision.clone())
                    .unwrap_or_else(|| "1".into());
                selected.push(ContextCandidate {
                    source_id: b.id.clone(),
                    source_revision: rev,
                    layer: "beacon",
                    attribution_header: format!("beacon:{} ({})", b.id, b.verification_status),
                    text,
                });

                let _ = store.conn().execute(
                    "UPDATE recall_beacons SET last_activated_at = ?1 WHERE id = ?2",
                    params![now, b.id],
                );

                // Bounded cycle-guarded expansion across shared source_refs if depth < max_expansion_depth.
                if depth < max_expansion_depth {
                    for sref in &b.source_refs {
                        for (cand_id, cand) in &by_id {
                            if !visited.contains(cand_id)
                                && cand.source_refs.iter().any(|r| r.source_id == sref.source_id)
                            {
                                frontier.push((cand_id.clone(), depth + 1));
                            }
                        }
                    }
                }
            }
        }

        Ok(selected)
    }
}
