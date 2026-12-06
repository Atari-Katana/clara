use std::collections::{HashMap, HashSet, VecDeque};

use rusqlite::params;

use crate::memory::{estimate_tokens, ContextCandidate, MemoryScope};
use crate::storage::SoulStore;

use super::{BeaconError, BeaconStore, RecallBeacon};

impl BeaconStore {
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
            if !Self::is_beacon_backing_active(store, &b)? {
                continue;
            }
            by_id.insert(b.id.clone(), b.clone());

            let mut hits = 0usize;
            for term in &query_terms {
                let in_title = b.title.to_lowercase().contains(term);
                let in_alias = b.aliases.iter().any(|a| a.to_lowercase().contains(term));
                let in_trig = b
                    .trigger_terms
                    .iter()
                    .any(|t| t.to_lowercase().contains(term));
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
            scored.push((score, b));
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.id.cmp(&b.1.id)));

        let mut selected = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        let mut per_source: HashMap<String, usize> = HashMap::new();
        let mut tokens_used = 0usize;

        for (_, beacon) in scored {
            if selected.len() >= max_selected {
                break;
            }
            let mut frontier = VecDeque::from([(beacon.id.clone(), 0usize)]);
            while let Some((curr_id, depth)) = frontier.pop_front() {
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
                    let mut neighbors: Vec<&RecallBeacon> = Vec::new();
                    let mut seen_neighbors: HashSet<&str> = HashSet::new();
                    for sref in &b.source_refs {
                        for (cand_id, cand) in &by_id {
                            if !visited.contains(cand_id)
                                && seen_neighbors.insert(cand_id.as_str())
                                && cand.source_refs.iter().any(|r| r.source_id == sref.source_id)
                            {
                                neighbors.push(cand);
                            }
                        }
                    }
                    neighbors.sort_by(|a, b| {
                        (!a.pinned)
                            .cmp(&(!b.pinned))
                            .then_with(|| b.priority.total_cmp(&a.priority))
                            .then_with(|| a.id.cmp(&b.id))
                    });
                    for cand in neighbors {
                        frontier.push_back((cand.id.clone(), depth + 1));
                    }
                }
            }
        }

        Ok(selected)
    }
}
