use std::fs;
use std::io::{Cursor, Write};
use std::time::Instant;

use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::tokenizer::BpeTokenizer;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::adapter::{CancellationToken, SoulEventKind};
use crate::codec::{decode_record, encode_record};
use crate::config::LibrarySettings;
use crate::coordinator::SoulTurnRequest;
#[cfg(any(test, feature = "test-utils"))]
use crate::embeddings::{EmbeddingProvider, TestVectorEmbedder};
use crate::embeddings::LexicalOnlyProvider;
use crate::library::scan_and_ingest_directory;
use crate::memory::{MemoryRecord, MemoryScope};
#[cfg(any(test, feature = "test-utils"))]
use crate::retrieval::VectorIndex;
use crate::retrieval::{HybridRetriever, RetrievalFilter};
use crate::storage::SoulStore;

use super::{make_dreadnought_coord, temp_bench_dir, ThroughputRow};

pub(super) fn bench_soul_throughput_stages(
    n: usize,
    tiny_cfg: &TransformerConfig,
    tiny_model: &TransformerModel,
    rows: &mut Vec<ThroughputRow>,
) {
    // 8. Clara's Soul LZ4 Codec Throughput (5,000 x 1 KiB records)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.lz4_bpe_safetensors"
        )
        .entered();
        let payload =
            "Clara Pennington structured record with Unicode — RTX 5060 Ti 16 GB.\n".repeat(16);
        let count = 5_000usize;
        let logical_mib = ((count * payload.len()) as f64) / (1024.0 * 1024.0);
        let (sample_enc, _) = encode_record(0, 0, payload.as_bytes(), 64, false);

        let t0 = Instant::now();
        let mut last_enc = Vec::new();
        for i in 0..count as u64 {
            let (e, _) = encode_record(i, i, payload.as_bytes(), 64, false);
            last_enc = e;
        }
        let enc_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        for _ in 0..count {
            let _ = decode_record(&sample_enc, 1024 * 1024).unwrap();
        }
        let dec_s = t1.elapsed().as_secs_f64();

        rows.push(ThroughputRow {
            name: "clara_soul_lz4_encode_5k".into(),
            samples: count,
            elapsed_ms: enc_s * 1000.0,
            primary_rate: logical_mib / enc_s.max(1e-9),
            primary_unit: "MiB/s".into(),
            secondary_metric: format!(
                "{:.0} records/s (ratio={:.2}x)",
                (count as f64) / enc_s.max(1e-9),
                (payload.len() as f64) / (last_enc.len() as f64)
            ),
        });
        rows.push(ThroughputRow {
            name: "clara_soul_lz4_decode_5k".into(),
            samples: count,
            elapsed_ms: dec_s * 1000.0,
            primary_rate: logical_mib / dec_s.max(1e-9),
            primary_unit: "MiB/s".into(),
            secondary_metric: format!("{:.0} records/s", (count as f64) / dec_s.max(1e-9)),
        });
    }

    // 8b. Dreadnought Pure-Rust BPE Tokenizer & Safetensors Throughput
    {
        let tok = BpeTokenizer::default_byte_bpe();
        let prose = "The Dreadnought pure-Rust inference engine runs RadixCache, RotorQuant Rq3Iso, EAGLE-3, and byte-level BPE locally on BEATRICE.\n".repeat(8);
        let iters = 500usize;
        let t0 = Instant::now();
        let mut total_toks = 0usize;
        for _ in 0..iters {
            let ids = tok.encode(&prose);
            let _ = tok.decode(&ids);
            total_toks += ids.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        let total_mib = ((iters * prose.len()) as f64) / (1024.0 * 1024.0);
        rows.push(ThroughputRow {
            name: "dreadnought_bpe_encode_decode".into(),
            samples: iters,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_toks as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("{:.1} MiB/s", total_mib / elapsed_s.max(1e-9)),
        });

        let st_bytes = tiny_model.to_safetensors_bytes();
        let st_iters = 50usize;
        let t1 = Instant::now();
        for _ in 0..st_iters {
            let b = tiny_model.to_safetensors_bytes();
            let _ = TransformerModel::from_safetensors_bytes(tiny_cfg.clone(), &b).unwrap();
        }
        let st_s = t1.elapsed().as_secs_f64();
        let st_mib = ((st_iters * st_bytes.len()) as f64) / (1024.0 * 1024.0);
        rows.push(ThroughputRow {
            name: "dreadnought_safetensors_roundtrip".into(),
            samples: st_iters,
            elapsed_ms: st_s * 1000.0,
            primary_rate: st_mib / st_s.max(1e-9),
            primary_unit: "MiB/s".into(),
            secondary_metric: format!("model_bytes={}", st_bytes.len()),
        });
    }

    // 9. Clara's Soul 10,000-Chunk Retrieval Throughput (200 queries)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.10k_retrieval"
        )
        .entered();
        let mut store = SoulStore::open_in_memory().unwrap();
        let now = SoulStore::now_secs();
        let tx = store.conn_mut().transaction().unwrap();
        let mut docs = Vec::with_capacity(10_000);
        for i in 0..10_000usize {
            let id = format!("tp_{i:05}");
            let txt = format!(
                "BEATRICE chunk #{i} covering Ryzen 5900X and GPU allocation policy {}",
                i % 97
            );
            let chash = MemoryRecord::compute_content_hash(&txt);
            let (env, _) = encode_record(i as u64, 1, txt.as_bytes(), 64, false);
            tx.execute(
                "INSERT INTO memory_items(id, source_kind, source_id, source_revision, content_hash, scope, project, observed_at, valid_from, valid_until, verification_status, superseded_by, confidence_hint, visibility, text_content, envelope, unavailable_at_source)
                 VALUES (?1, 'imported_claim', 'tp_corpus', '1', ?2, 'personal', '', ?3, ?3, NULL, 'verified', NULL, 0.8, 'visible', ?4, ?5, 0)",
                rusqlite::params![id, chash, now, txt, env],
            )
            .unwrap();
            tx.execute(
                "INSERT INTO memory_fts(id, text_content) VALUES (?1, ?2)",
                rusqlite::params![id, txt],
            )
            .unwrap();
            docs.push((id, txt));
        }
        tx.commit().unwrap();

        let lex = LexicalOnlyProvider::new("benchmark FTS5", "chk1");
        let filter = RetrievalFilter::default();
        let _ = HybridRetriever::search(&store, &lex, None, "Ryzen GPU policy", &filter).unwrap();
        let q_count = 200usize;
        let t0 = Instant::now();
        for _ in 0..q_count {
            let _ = HybridRetriever::search(
                &store,
                &lex,
                None,
                "BEATRICE Ryzen 5900X policy",
                &filter,
            )
            .unwrap();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "clara_soul_10k_fts5_retrieval_qps".into(),
            samples: q_count,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (q_count as f64) / elapsed_s.max(1e-9),
            primary_unit: "queries/s".into(),
            secondary_metric: format!("{:.2} ms/query avg", (elapsed_s * 1000.0) / q_count as f64),
        });

        #[cfg(any(test, feature = "test-utils"))]
        {
            let embedder = TestVectorEmbedder::new(64, "tp_v1", "chk1");
            let mut vidx = VectorIndex::new(embedder.space_id().clone()).unwrap();
            for batch in docs.chunks(500) {
                let refs: Vec<&str> = batch.iter().map(|(_, t)| t.as_str()).collect();
                let vecs = embedder.embed_documents(&refs).unwrap();
                for ((id, _), v) in batch.iter().zip(vecs.iter()) {
                    vidx.upsert(embedder.space_id(), "memory", id, v).unwrap();
                }
            }
            let _ = HybridRetriever::search(
                &store,
                &embedder,
                Some(&vidx),
                "Ryzen GPU policy",
                &filter,
            )
            .unwrap();
            let t1 = Instant::now();
            for _ in 0..q_count {
                let _ = HybridRetriever::search(
                    &store,
                    &embedder,
                    Some(&vidx),
                    "BEATRICE Ryzen 5900X policy",
                    &filter,
                )
                .unwrap();
            }
            let elapsed_vec_s = t1.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: "clara_soul_10k_hybrid_retrieval_qps".into(),
                samples: q_count,
                elapsed_ms: elapsed_vec_s * 1000.0,
                primary_rate: (q_count as f64) / elapsed_vec_s.max(1e-9),
                primary_unit: "queries/s".into(),
                secondary_metric: format!(
                    "{:.2} ms/query avg",
                    (elapsed_vec_s * 1000.0) / q_count as f64
                ),
            });
        }
        #[cfg(not(any(test, feature = "test-utils")))]
        let _ = docs;
    }

    // 10. Clara's Soul Library Ingestion Throughput (40 real Markdown/DOCX/HTML/ODT files)
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.library_ingest"
        )
        .entered();
        let tmp = temp_bench_dir("ingest_tp");
        let lib = tmp.join("lib");
        fs::create_dir_all(&lib).unwrap();
        let mut total_bytes = 0usize;
        for i in 0..40usize {
            match i % 4 {
                0 => {
                    let mut buf = Cursor::new(Vec::new());
                    docx_rs::Docx::new()
                        .add_paragraph(docx_rs::Paragraph::new().add_run(
                            docx_rs::Run::new().add_text(format!(
                                "Document {i}: ClaraOS hardware notes on BEATRICE."
                            )),
                        ))
                        .build()
                        .pack(&mut buf)
                        .unwrap();
                    let b = buf.into_inner();
                    total_bytes += b.len();
                    let p = lib.join(format!("doc_{i:02}.docx"));
                    fs::write(&p, b).unwrap();
                }
                1 => {
                    let html = format!(
                        "<html><body><h1>Doc {i}</h1><p>BEATRICE HTML telemetry entry {i}.</p></body></html>"
                    );
                    total_bytes += html.len();
                    let p = lib.join(format!("doc_{i:02}.html"));
                    fs::write(&p, html).unwrap();
                }
                2 => {
                    let mut odt_buf = Cursor::new(Vec::new());
                    {
                        let mut zw = ZipWriter::new(&mut odt_buf);
                        zw.start_file(
                            "mimetype",
                            SimpleFileOptions::default()
                                .compression_method(CompressionMethod::Stored),
                        )
                        .unwrap();
                        zw.write_all(b"application/vnd.oasis.opendocument.text")
                            .unwrap();
                        zw.start_file(
                            "content.xml",
                            SimpleFileOptions::default()
                                .compression_method(CompressionMethod::Deflated),
                        )
                        .unwrap();
                        let xml = format!(
                            r#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text><text:p>BEATRICE ODT telemetry {i}.</text:p></office:text></office:body></office:document-content>"#
                        );
                        zw.write_all(xml.as_bytes()).unwrap();
                        zw.finish().unwrap();
                    }
                    let b = odt_buf.into_inner();
                    total_bytes += b.len();
                    let p = lib.join(format!("doc_{i:02}.odt"));
                    fs::write(&p, b).unwrap();
                }
                _ => {
                    let txt = format!(
                        "# Document {i}\n\nBEATRICE workstation telemetry entry {i} with Dreadnought.\n"
                    )
                    .repeat(6);
                    total_bytes += txt.len();
                    let p = lib.join(format!("doc_{i:02}.md"));
                    fs::write(&p, txt).unwrap();
                }
            }
        }
        let mut store = SoulStore::open_in_memory().unwrap();
        let t0 = Instant::now();
        let rep =
            scan_and_ingest_directory(&mut store, &lib, &LibrarySettings::default(), 600).unwrap();
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "clara_soul_library_ingest_40_docs".into(),
            samples: rep.ingested,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (rep.ingested as f64) / elapsed_s.max(1e-9),
            primary_unit: "docs/s".into(),
            secondary_metric: format!(
                "{:.1} KiB/s",
                (total_bytes as f64 / 1024.0) / elapsed_s.max(1e-9)
            ),
        });
        let _ = fs::remove_dir_all(&tmp);
    }

    // 11. End-to-End SoulCoordinator + Dreadnought Throughput
    {
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "throughput.coordinator_e2e"
        )
        .entered();
        let tmp = temp_bench_dir("coord_tp");
        let coord = make_dreadnought_coord(&tmp, "basic", false);
        let _ = coord.handle_turn(SoulTurnRequest {
            session_id: "tp_s".into(),
            request_id: "tp_w".into(),
            turn_id: "tp_tw".into(),
            user_message: "Warmup".into(),
            allowed_scopes: vec![MemoryScope::Personal],
            active_project: None,
            is_nvsr_fiction: false,
            max_output_tokens: 16,
            cancellation: CancellationToken::new(),
            operational_evidence: Vec::new(),
        });
        let t0 = Instant::now();
        let mut toks = 0usize;
        for i in 0..n {
            let out = coord
                .handle_turn(SoulTurnRequest {
                    session_id: "tp_s".into(),
                    request_id: format!("tp_r_{i}"),
                    turn_id: format!("tp_t_{i}"),
                    user_message: "Status check on Dreadnought throughput.".into(),
                    allowed_scopes: vec![MemoryScope::Personal],
                    active_project: None,
                    is_nvsr_fiction: false,
                    max_output_tokens: 16,
                    cancellation: CancellationToken::new(),
                    operational_evidence: Vec::new(),
                })
                .unwrap();
            toks += out
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    SoulEventKind::Usage {
                        completion_tokens, ..
                    } => Some(completion_tokens),
                    _ => None,
                })
                .sum::<usize>();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "soul_coordinator_dreadnought_e2e".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (n as f64) / elapsed_s.max(1e-9),
            primary_unit: "turns/s".into(),
            secondary_metric: format!("{:.1} exact_tokens/s", (toks as f64) / elapsed_s.max(1e-9)),
        });
        let _ = fs::remove_dir_all(&tmp);
    }
}
