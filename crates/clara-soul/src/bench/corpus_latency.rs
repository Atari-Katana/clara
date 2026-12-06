use std::time::Instant;

use crate::codec::encode_record;
#[cfg(any(test, feature = "test-utils"))]
use crate::embeddings::{EmbeddingProvider, TestVectorEmbedder};
use crate::embeddings::LexicalOnlyProvider;
use crate::memory::MemoryRecord;
#[cfg(any(test, feature = "test-utils"))]
use crate::retrieval::VectorIndex;
use crate::retrieval::{HybridRetriever, RetrievalFilter};
use crate::storage::SoulStore;

use super::{summarize, LatencySummary, NotRunEntry};

pub(super) fn bench_10k_corpus(
    n: usize,
    measurements: &mut Vec<LatencySummary>,
    _not_run: &mut Vec<NotRunEntry>,
) {
    let mut store = SoulStore::open_in_memory().unwrap();
    let now = SoulStore::now_secs();
    let tx = store.conn_mut().transaction().unwrap();
    for i in 0..10_000usize {
        let id = format!("chunk_{i:05}");
        let text = if i == 4242 {
            "Workstation BEATRICE uses RTX 5060 Ti 16 GB VRAM and Ryzen 9 5900X with 32 GB RAM."
                .to_string()
        } else {
            format!(
                "Archive note #{i} covering modular subsystem telemetry and verification item {}.",
                i % 97
            )
        };
        let chash = MemoryRecord::compute_content_hash(&text);
        let (env, _) = encode_record(i as u64, 1, text.as_bytes(), 64, false);
        tx.execute(
            "INSERT INTO memory_items(id, source_kind, source_id, source_revision, content_hash, scope, project, observed_at, valid_from, valid_until, verification_status, superseded_by, confidence_hint, visibility, text_content, envelope, unavailable_at_source)
             VALUES (?1, 'imported_claim', 'corpus_10k', '1', ?2, 'personal', '', ?3, ?3, NULL, 'verified', NULL, 0.8, 'visible', ?4, ?5, 0)",
            rusqlite::params![id, chash, now, text, env],
        )
        .unwrap();
        tx.execute(
            "INSERT INTO memory_fts(id, text_content) VALUES (?1, ?2)",
            rusqlite::params![id, text],
        )
        .unwrap();
    }
    tx.commit().unwrap();

    let lex = LexicalOnlyProvider::new("benchmark lexical FTS5", "chk1");
    let filter = RetrievalFilter::default();
    let _ = HybridRetriever::search(&store, &lex, None, "RTX 5060 Ti", &filter).unwrap();
    let mut fts_times = Vec::with_capacity(n.max(20));
    let mut found_fts = false;
    for _ in 0..n.max(20) {
        let t0 = Instant::now();
        let rep = HybridRetriever::search(
            &store,
            &lex,
            None,
            "BEATRICE RTX 5060 Ti GPU",
            &filter,
        )
        .unwrap();
        fts_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        if rep.results.iter().any(|r| r.id == "chunk_04242") {
            found_fts = true;
        }
    }
    measurements.push(summarize(
        "warm_10k_chunk_fts5_retrieval",
        fts_times,
        0,
        format!("found_target={found_fts}"),
    ));

    #[cfg(any(test, feature = "test-utils"))]
    {
        let embedder = TestVectorEmbedder::new(64, "bench_v1", "chk1");
        let mut vidx = VectorIndex::new(embedder.space_id().clone()).unwrap();
        let batch_docs: Vec<String> = (0..10_000usize)
            .map(|i| {
                if i == 4242 {
                    "Workstation BEATRICE uses RTX 5060 Ti 16 GB VRAM and Ryzen 9 5900X with 32 GB RAM.".to_string()
                } else {
                    format!("Archive note #{i} telemetry item {}", i % 97)
                }
            })
            .collect();
        for (chunk_idx, slice) in batch_docs.chunks(500).enumerate() {
            let refs: Vec<&str> = slice.iter().map(|s| s.as_str()).collect();
            let vecs = embedder.embed_documents(&refs).unwrap();
            for (j, vec) in vecs.iter().enumerate() {
                let id = format!("chunk_{:05}", chunk_idx * 500 + j);
                vidx.upsert(embedder.space_id(), "memory", &id, vec).unwrap();
            }
        }

        let _ = HybridRetriever::search(&store, &embedder, Some(&vidx), "RTX 5060 Ti", &filter)
            .unwrap();
        let mut times = Vec::with_capacity(n.max(20));
        let mut found_target = false;
        for _ in 0..n.max(20) {
            let t0 = Instant::now();
            let rep = HybridRetriever::search(
                &store,
                &embedder,
                Some(&vidx),
                "BEATRICE RTX 5060 Ti GPU",
                &filter,
            )
            .unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            if rep.results.iter().any(|r| r.id == "chunk_04242") {
                found_target = true;
            }
        }
        measurements.push(summarize(
            "warm_10k_chunk_hybrid_retrieval",
            times,
            0,
            format!("found_target={found_target}"),
        ));
    }

    #[cfg(not(any(test, feature = "test-utils")))]
    _not_run.push(NotRunEntry {
        name: "warm_10k_chunk_hybrid_retrieval".into(),
        reason: "Default build excludes TestVectorEmbedder; provision local BGE-small-en-v1.5 ONNX or HTTP embedding server (or run with --features test-utils) for vector RRF measurement.".into(),
    });
}
