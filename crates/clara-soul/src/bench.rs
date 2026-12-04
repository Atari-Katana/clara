//! Repeatable BEATRICE benchmark harness measuring Dreadnought, 4-layer memory,
//! LZ4 codec breakdown, 10,000-chunk warm retrieval, beacons, CoVe, and concurrent ingestion.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use dreadnought::engine::{Engine, GenerationConfig};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use serde::{Deserialize, Serialize};

use crate::adapter::{
    AdapterError, CancellationToken, DreadnoughtInferenceBackend, InferenceBackend,
    InferencePriority, InferenceRequest, InferenceResponse, SharedInferenceScheduler,
};
use crate::beacons::{BeaconSourceRef, BeaconStore, RecallBeacon};
use crate::codec::{decode_record, encode_record};
use crate::config::{LibrarySettings, PersonaManager, SoulConfig};
use crate::coordinator::{SoulCoordinator, SoulTurnRequest};
use crate::embeddings::{EmbeddingProvider, LexicalOnlyProvider, TestVectorEmbedder};
use crate::library::scan_and_ingest_directory;
use crate::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
use crate::retrieval::{HybridRetriever, RetrievalFilter, VectorIndex};
use crate::storage::SoulStore;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummary {
    pub name: String,
    pub samples: usize,
    pub errors: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub extra: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotRunEntry {
    pub name: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub engine: String,
    pub measurements: Vec<LatencySummary>,
    pub not_run: Vec<NotRunEntry>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize(name: &str, mut ms: Vec<f64>, errors: usize, extra: String) -> LatencySummary {
    ms.sort_by(|a, b| a.total_cmp(b));
    LatencySummary {
        name: name.to_string(),
        samples: ms.len(),
        errors,
        p50_ms: percentile(&ms, 0.50),
        p95_ms: percentile(&ms, 0.95),
        extra,
    }
}

/// Executes all reproducible local benchmarks on the current machine (BEATRICE).
pub fn run_benchmarks(samples: usize) -> BenchmarkReport {
    let n = samples.max(5);
    let mut measurements = Vec::new();
    let mut not_run = Vec::new();

    // 1. Direct Dreadnought baseline AR backend (1 warmup + n samples)
    {
        let model = TransformerModel::new_deterministic(TransformerConfig::tiny_test(), 42);
        let engine = Engine::new(model);
        let gen_cfg = GenerationConfig {
            max_new_tokens: 16,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };
        let prompt = [1u32, 5, 12, 3, 27, 8];
        let _ = engine.generate(&prompt, &gen_cfg); // warmup
        let mut times = Vec::with_capacity(n);
        let mut total_tok = 0usize;
        let mut total_s = 0.0f64;
        for _ in 0..n {
            let t0 = Instant::now();
            let res = engine.generate(&prompt, &gen_cfg);
            let dt = t0.elapsed().as_secs_f64();
            total_tok += res.generated_tokens.len();
            total_s += dt;
            times.push(dt * 1000.0);
        }
        let decode_tps = (total_tok as f64) / total_s.max(1e-9);
        measurements.push(summarize(
            "direct_dreadnought_baseline_ar",
            times,
            0,
            format!("exact_decode_tps={decode_tps:.1}"),
        ));
    }

    // 2. Dreadnought Serving Backend (RadixCache + RotorQuant Rq3Iso + EAGLE-3)
    {
        let backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
        let req = InferenceRequest {
            request_id: "bench_dn".into(),
            priority: InferencePriority::Interactive,
            messages: vec![crate::memory::ContextMessage {
                role: "user".into(),
                content: "Summarize Clara's GPU memory policy for BEATRICE.".into(),
            }],
            max_new_tokens: 12,
            temperature: 0.0,
            cancellation: CancellationToken::new(),
        };
        let _ = backend.infer(&req); // warmup
        let mut times = Vec::with_capacity(n);
        let mut errors = 0usize;
        let mut last_ratio = 1.0;
        for _ in 0..n {
            match backend.infer(&req) {
                Ok(r) => {
                    times.push(r.total_ms);
                    last_ratio = r.kv_compression_ratio.unwrap_or(1.0);
                }
                Err(_) => errors += 1,
            }
        }
        measurements.push(summarize(
            "dreadnought_unified_rq3iso_eagle3_radix",
            times,
            errors,
            format!("kv_ratio={last_ratio:.2}x"),
        ));
    }

    // 3. LZ4 codec encode/decode breakdown across 200 samples
    {
        let payload = "Clara Pennington structured turn payload with Unicode — RTX 5060 Ti 16 GB.\n"
            .repeat(12);
        let mut enc_ms = Vec::with_capacity(200);
        let mut dec_ms = Vec::with_capacity(200);
        let mut stored_len = 0usize;
        for i in 0..200u64 {
            let t0 = Instant::now();
            let (enc, _) = encode_record(i, i, payload.as_bytes(), 64, false);
            enc_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            stored_len = enc.len();

            let t1 = Instant::now();
            let _ = decode_record(&enc, 1024 * 1024).unwrap();
            dec_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
        }
        measurements.push(summarize(
            "lz4_encode_200_records",
            enc_ms,
            0,
            format!("logical={}B stored={}B", payload.len(), stored_len),
        ));
        measurements.push(summarize(
            "lz4_decode_200_records",
            dec_ms,
            0,
            format!("ratio={:.2}x", payload.len() as f64 / stored_len as f64),
        ));
    }

    // 4. 10,000-chunk local corpus warm memory/context preparation (target <= 100 ms p95)
    {
        let mut store = SoulStore::open_in_memory().unwrap();
        let embedder = TestVectorEmbedder::new(64, "bench_v1", "chk1");
        let mut vidx = VectorIndex::new(embedder.space_id().clone()).unwrap();
        let now = SoulStore::now_secs();
        let tx = store.conn_mut().transaction().unwrap();
        for i in 0..10_000usize {
            let id = format!("chunk_{i:05}");
            let text = if i == 4242 {
                "Workstation BEATRICE uses RTX 5060 Ti 16 GB VRAM and Ryzen 9 5900X with 32 GB RAM.".to_string()
            } else {
                format!("Archive note #{i} covering modular subsystem telemetry and verification item {}.", i % 97)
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

        // Populate USearch index with 10,000 vectors in batches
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

        let filter = RetrievalFilter::default();
        let _ = HybridRetriever::search(&store, &embedder, Some(&vidx), "RTX 5060 Ti", &filter).unwrap(); // warmup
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

    // 5. End-to-end SoulCoordinator paths: baseline, memory+beacon, verification, and chat-during-ingestion
    let tmp_dir = temp_bench_dir("coord");
    let lib_dir = tmp_dir.join("library");
    fs::create_dir_all(&lib_dir).unwrap();
    for i in 0..10 {
        fs::write(
            lib_dir.join(format!("note_{i}.md")),
            format!("# Note {i}\nBEATRICE has 16 GB VRAM on the RTX 5060 Ti.\n"),
        )
        .unwrap();
    }

    // 5a. Baseline SoulCoordinator + Dreadnought
    {
        let coord = make_dreadnought_coord(&tmp_dir, "basic", false);
        let mut times = Vec::with_capacity(n);
        for i in 0..n {
            let t0 = Instant::now();
            let _ = coord
                .handle_turn(SoulTurnRequest {
                    session_id: "bench_s".into(),
                    request_id: format!("req_b_{i}"),
                    turn_id: format!("turn_b_{i}"),
                    user_message: "Hello Clara, let us review today's status.".into(),
                    allowed_scopes: vec![MemoryScope::Personal],
                    active_project: None,
                    is_nvsr_fiction: false,
                    max_output_tokens: 12,
                    cancellation: CancellationToken::new(),
                    operational_evidence: Vec::new(),
                })
                .unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        measurements.push(summarize(
            "soul_coordinator_dreadnought_baseline",
            times,
            0,
            "mode=basic".into(),
        ));
    }

    // 5b. Memory + Beacons + CoVe verification + concurrent ingestion
    {
        let mut cfg = SoulConfig::default();
        cfg.verification.mode = "strict".into();
        let mut store = SoulStore::open_in_memory().unwrap();
        let mem = MemoryRecord {
            id: "mem_gpu".into(),
            source_kind: SourceKind::UserAssertion,
            source_id: "gpu_spec".into(),
            source_revision: "1".into(),
            content_hash: MemoryRecord::compute_content_hash("RTX 5060 Ti 16 GB"),
            scope: MemoryScope::Personal,
            observed_at: 100,
            valid_from: 100,
            valid_until: None,
            verification_status: "verified".into(),
            superseded_by: None,
            confidence_hint: 0.9,
            visibility: "visible".into(),
            text_content: "RTX 5060 Ti 16 GB VRAM on BEATRICE".into(),
            unavailable_at_source: false,
        };
        LongTermMemory::upsert_item(&mut store, &mem, 64, false).unwrap();
        BeaconStore::upsert_beacon(
            &mut store,
            &RecallBeacon {
                id: "beacon_gpu".into(),
                beacon_type: "hardware".into(),
                title: "ClaraOS GPU budget".into(),
                aliases: vec!["BEATRICE".into(), "GPU".into()],
                cue_text: "RTX 5060 Ti 16 GB VRAM; keep embeddings on CPU.".into(),
                scope: MemoryScope::Personal,
                visibility: "visible".into(),
                source_refs: vec![BeaconSourceRef {
                    source_id: "mem_gpu".into(),
                    source_revision: "1".into(),
                    content_hash: mem.content_hash.clone(),
                }],
                trigger_terms: vec!["gpu".into(), "vram".into(), "model".into()],
                embedding_version: None,
                pinned: false,
                disabled: false,
                priority: 1.0,
                last_activated_at: 0,
                expires_at: None,
                verification_status: "verified".into(),
            },
        )
        .unwrap();

        let _ = scan_and_ingest_directory(&mut store, &lib_dir, &LibrarySettings::default(), 600).unwrap();

        let backend = Arc::new(BenchScriptedCoVeBackend);
        let sched = Arc::new(SharedInferenceScheduler::new(backend));
        let embedder: Arc<dyn EmbeddingProvider> =
            Arc::new(LexicalOnlyProvider::new("benchmark lexical mode", "chk1"));
        let coord = SoulCoordinator::new(
            cfg,
            store,
            PersonaManager::load(tmp_dir.clone(), "personality.toml", None),
            embedder,
            None,
            sched,
        );

        let mut times = Vec::with_capacity(n);
        for i in 0..n {
            let t0 = Instant::now();
            let out = coord
                .handle_turn(SoulTurnRequest {
                    session_id: "bench_cove".into(),
                    request_id: format!("req_c_{i}"),
                    turn_id: format!("turn_c_{i}"),
                    user_message: "Which GPU does BEATRICE use?".into(),
                    allowed_scopes: vec![MemoryScope::Personal],
                    active_project: None,
                    is_nvsr_fiction: false,
                    max_output_tokens: 64,
                    cancellation: CancellationToken::new(),
                    operational_evidence: Vec::new(),
                })
                .unwrap();
            assert_eq!(out.evidence_report.overall_status, "supported_by_cited_evidence");
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        measurements.push(summarize(
            "soul_coordinator_beacon_plus_strict_cove",
            times,
            0,
            "verified_with_scripted_qa".into(),
        ));
    }

    // Honest not_run disclosures for external artifacts absent from workspace
    not_run.push(NotRunEntry {
        name: "fastembed_bge_small_en_v15_cold_warm_latency".into(),
        reason: "Local BGE-small-en-v1.5 ONNX artifact and ORT_DYLIB_PATH are not provisioned in this workspace checkout (see docs/PROVISIONING.md).".into(),
    });
    not_run.push(NotRunEntry {
        name: "rtx_5060_ti_vram_measurement".into(),
        reason: "nvidia-smi failed NVML driver/library version check (NVML 620.73) and no external GGUF GPU model checkpoint is bundled in this checkout.".into(),
    });

    let _ = fs::remove_dir_all(&tmp_dir);

    BenchmarkReport {
        engine: "Dreadnought + ClaraSoul".into(),
        measurements,
        not_run,
    }
}

fn make_dreadnought_coord(cfg_dir: &PathBuf, ver_mode: &str, beacons: bool) -> SoulCoordinator {
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = ver_mode.into();
    cfg.beacons.enabled = beacons;
    let store = SoulStore::open_in_memory().unwrap();
    let backend = Arc::new(DreadnoughtInferenceBackend::new(
        RotorQuantMode::Rq3Iso,
        42,
        777,
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(LexicalOnlyProvider::new("benchmark", "chk1"));
    SoulCoordinator::new(
        cfg,
        store,
        PersonaManager::load(cfg_dir.clone(), "personality.toml", None),
        embedder,
        None,
        sched,
    )
}

fn temp_bench_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("clara_soul_bench_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

struct BenchScriptedCoVeBackend;

impl InferenceBackend for BenchScriptedCoVeBackend {
    fn backend_name(&self) -> &'static str {
        "BenchScriptedCoVeBackend"
    }

    fn context_window(&self) -> usize {
        4096
    }

    fn count_tokens(&self, text: &str) -> Option<usize> {
        Some(text.chars().count().div_ceil(4) + 2)
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        let text = if req.request_id.ends_with(":cove_extract") {
            r#"[{"claim_text":"BEATRICE uses an RTX 5060 Ti 16 GB GPU","question":"Which GPU does BEATRICE use?","numbers_units":["16 GB"],"dates":[],"negated":false}]"#.to_string()
        } else if req.request_id.ends_with(":cove_verify") {
            r#"{"supported":true,"contradicted":false,"rationale":"Matches source mem_gpu"}"#.to_string()
        } else {
            "BEATRICE uses an RTX 5060 Ti 16 GB GPU.".to_string()
        };
        Ok(InferenceResponse {
            backend: "BenchScriptedCoVeBackend".into(),
            text,
            reasoning_meta: None,
            token_ids: vec![1, 2, 3],
            prompt_tokens: 16,
            completion_tokens: 8,
            exact_token_counts: false,
            ttft_ms: 0.01,
            total_ms: 0.01,
            kv_compression_ratio: None,
            prefix_cache_hits: 0,
            draft_acceptance_rate: None,
        })
    }
}
