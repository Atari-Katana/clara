mod hybrid_tests;
mod vector_tests;

use std::fs;
use std::path::PathBuf;

use crate::memory::{MemoryRecord, MemoryScope, SourceKind};

use super::VectorIndex;

pub(super) struct TempIndexGuard(pub(super) PathBuf);

impl Drop for TempIndexGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_file(self.0.with_extension("meta.json"));
        let _ = fs::remove_file(self.0.with_extension("usearch.stage"));
        let _ = fs::remove_file(self.0.with_extension("meta.json.stage"));
    }
}

pub(super) fn make_mem(id: &str, scope: MemoryScope, text: &str) -> MemoryRecord {
    MemoryRecord {
        id: id.into(),
        source_kind: SourceKind::UserAssertion,
        source_id: id.into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash(text),
        scope,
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

pub(super) fn assert_index_maps_consistent(idx: &VectorIndex) {
    assert_eq!(idx.key_to_record.len(), idx.record_to_key.len());
    for (&key, (kind, id)) in &idx.key_to_record {
        let composite = format!("{kind}:{id}");
        assert_eq!(idx.record_to_key.get(&composite), Some(&key));
    }
}
