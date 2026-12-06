mod context_tests;
mod retention_tests;

use rusqlite::params;

use crate::storage::SoulStore;

use super::{MemoryRecord, MemoryScope, SourceKind};

pub(super) fn mk_record(id: &str, source_id: &str, kind: SourceKind, text: &str) -> MemoryRecord {
    MemoryRecord {
        id: id.into(),
        source_kind: kind,
        source_id: source_id.into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash(text),
        scope: MemoryScope::Personal,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "user_stated".into(),
        superseded_by: None,
        confidence_hint: 0.9,
        visibility: "visible".into(),
        text_content: text.into(),
        unavailable_at_source: false,
    }
}

pub(super) fn insert_test_beacon(store: &SoulStore, id: &str, source_id: &str) {
    let refs_json = serde_json::json!([{
        "source_id": source_id,
        "source_revision": "1",
        "content_hash": "abc"
    }])
    .to_string();
    store
        .conn()
        .execute(
            "INSERT INTO recall_beacons(
                id, beacon_type, title, aliases_json, cue_text, scope, visibility,
                source_refs_json, trigger_terms_json, embedding_version, pinned, disabled,
                priority, last_activated_at, expires_at, verification_status
             ) VALUES (?1, 'fact', 'Title', '[]', 'Cue', '\"Personal\"', 'visible',
                       ?2, '[]', NULL, 0, 0, 1.0, 0, NULL, 'verified')",
            params![id, refs_json],
        )
        .unwrap();
}
