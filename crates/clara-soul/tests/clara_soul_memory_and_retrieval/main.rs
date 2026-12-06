mod http_embed_tests;
mod layers_tests;
mod retrieval_tests;

use clara_soul::memory::{MemoryRecord, MemoryScope, SourceKind};

pub(crate) fn mk_rec(
    id: &str,
    src_id: &str,
    kind: SourceKind,
    scope: MemoryScope,
    text: &str,
) -> MemoryRecord {
    MemoryRecord {
        id: id.into(),
        source_kind: kind,
        source_id: src_id.into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash(text),
        scope,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "verified".into(),
        superseded_by: None,
        confidence_hint: 0.8,
        visibility: "visible".into(),
        text_content: text.into(),
        unavailable_at_source: false,
    }
}
