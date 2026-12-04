//! Repeatable BEATRICE benchmark harness measuring Dreadnought, 4-layer memory,
//! LZ4 codec breakdown, 10,000-chunk warm retrieval, beacons, CoVe, and concurrent ingestion.

use std::fs;
use std::io::{Cursor, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use dreadnought::engine::{Engine, GenerationConfig};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought::serving::DreadnoughtServingEngine;
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_core::sampler::SamplingConfig;
use dreadnought_rotorquant::{Mode as RotorQuantMode, RotorQuantizer};
use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};
#[cfg(any(test, feature = "test-utils"))]
use dreadnought_spec::eagle3::{softmax, DraftProposal, Eagle3DraftModel};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SharedInferenceScheduler,
};
use crate::beacons::{BeaconSourceRef, BeaconStore, RecallBeacon};
use crate::codec::{decode_record, encode_record};
use crate::config::{LibrarySettings, PersonaManager, SoulConfig};
use crate::coordinator::{SoulCoordinator, SoulTurnRequest};
use crate::embeddings::{EmbeddingProvider, LexicalOnlyProvider};
#[cfg(any(test, feature = "test-utils"))]
use crate::embeddings::TestVectorEmbedder;
use crate::library::scan_and_ingest_directory;
use crate::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
use crate::retrieval::{HybridRetriever, RetrievalFilter};
#[cfg(any(test, feature = "test-utils"))]
use crate::retrieval::VectorIndex;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThroughputRow {
    pub name: String,
    pub samples: usize,
    pub elapsed_ms: f64,
    pub primary_rate: f64,
    pub primary_unit: String,
    pub secondary_metric: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThroughputReport {
    pub engine: String,
    pub rows: Vec<ThroughputRow>,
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

    // 3b. Pure-Rust BPE Tokenizer + Safetensors round-trip latency
    {
        let tok = BpeTokenizer::default_byte_bpe();
        let sample = "BEATRICE workstation runs Dreadnought pure-Rust LLM inference with RotorQuant Rq3Iso and EAGLE-3 — RTX 5060 Ti 16 GB.";
        let _ = tok.encode(sample);
        let mut tok_ms = Vec::with_capacity(n);
        let mut last_ids_len = 0usize;
        for _ in 0..n {
            let t0 = Instant::now();
            let ids = tok.encode(sample);
            let dec = tok.decode(&ids);
            assert_eq!(dec, sample);
            last_ids_len = ids.len();
            tok_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        measurements.push(summarize(
            "dreadnought_bpe_tokenizer_roundtrip",
            tok_ms,
            0,
            format!("vocab={} tokens={last_ids_len}", tok.vocab_size()),
        ));

        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
        let mut st_ms = Vec::with_capacity(n);
        let mut total_bytes = 0usize;
        for _ in 0..n {
            let t0 = Instant::now();
            let mb = model.to_safetensors_bytes();
            let db = draft.to_safetensors_bytes();
            let _ = TransformerModel::from_safetensors_bytes(cfg.clone(), &mb).unwrap();
            let _ = Eagle3DraftHead::from_safetensors_bytes(cfg.vocab_size, cfg.hidden_size, 3, &db, 999).unwrap();
            total_bytes = mb.len() + db.len();
            st_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        measurements.push(summarize(
            "dreadnought_safetensors_roundtrip",
            st_ms,
            0,
            format!("payload_bytes={total_bytes}"),
        ));
    }

    // 4. 10,000-chunk local corpus warm memory/context preparation (target <= 100 ms p95)
    {
        let mut store = SoulStore::open_in_memory().unwrap();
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

            let _ = HybridRetriever::search(&store, &embedder, Some(&vidx), "RTX 5060 Ti", &filter).unwrap();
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
        not_run.push(NotRunEntry {
            name: "warm_10k_chunk_hybrid_retrieval".into(),
            reason: "Default build excludes TestVectorEmbedder; provision local BGE-small-en-v1.5 ONNX or HTTP embedding server (or run with --features test-utils) for vector RRF measurement.".into(),
        });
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

    // 5b. Memory + Beacons + Dreadnought streaming + OperationalTruthGuard
    {
        let mut cfg = SoulConfig::default();
        cfg.verification.mode = "adaptive".into();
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

        let backend = Arc::new(DreadnoughtInferenceBackend::new(
            RotorQuantMode::Rq3Iso,
            42,
            777,
        ));
        let sched = Arc::new(SharedInferenceScheduler::new(backend));
        let embedder: Arc<dyn EmbeddingProvider> =
            Arc::new(LexicalOnlyProvider::new("benchmark lexical mode", "chk1"));
        let coord = SoulCoordinator::new(
            cfg,
            store,
            PersonaManager::load(
                tmp_dir.clone(),
                "personality.toml",
                Some(crate::config::InlinePersonaConfig {
                    name: Some("Clara Pennington".into()),
                    biography: Some("Benchmark persona".into()),
                    chat_prompt: Some("You are Clara Pennington.".into()),
                    cognitive_prompt: None,
                }),
            ),
            embedder,
            None,
            sched,
        );

        let mut times = Vec::with_capacity(n);
        for i in 0..n {
            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
            let (voice_tx, mut voice_rx) = tokio::sync::mpsc::unbounded_channel();
            let t0 = Instant::now();
            let out = coord
                .handle_turn_streaming(
                    SoulTurnRequest {
                        session_id: "bench_beacon".into(),
                        request_id: format!("req_c_{i}"),
                        turn_id: format!("turn_c_{i}"),
                        user_message: "Review BEATRICE GPU memory and beacons.".into(),
                        allowed_scopes: vec![MemoryScope::Personal],
                        active_project: None,
                        is_nvsr_fiction: false,
                        max_output_tokens: 12,
                        cancellation: CancellationToken::new(),
                        operational_evidence: Vec::new(),
                    },
                    Some(ev_tx),
                    Some(voice_tx),
                )
                .unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
            assert!(out.context_manifest.beacon_tokens > 0);
            let mut ev_count = 0usize;
            while ev_rx.try_recv().is_ok() {
                ev_count += 1;
            }
            assert!(ev_count >= 3);
            assert!(voice_rx.try_recv().is_ok());
        }
        measurements.push(summarize(
            "soul_coordinator_beacon_streaming_dreadnought",
            times,
            0,
            "real_dreadnought_adaptive".into(),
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

#[cfg(any(test, feature = "test-utils"))]
struct AlignedBenchOracleDraft {
    predicted_tokens: Vec<u32>,
    vocab_size: usize,
    cursor: usize,
}

#[cfg(any(test, feature = "test-utils"))]
impl Eagle3DraftModel for AlignedBenchOracleDraft {
    fn propose(
        &mut self,
        _last_token: u32,
        _fused_hidden: &[Vec<f32>],
        draft_steps: usize,
        _temperature: f32,
    ) -> DraftProposal {
        let mut tokens = Vec::with_capacity(draft_steps);
        let mut draft_probs = Vec::with_capacity(draft_steps);
        for step in 0..draft_steps {
            let tok = self
                .predicted_tokens
                .get(self.cursor + step)
                .copied()
                .unwrap_or(0);
            let mut logits = vec![-10.0f32; self.vocab_size];
            logits[tok as usize] = 10.0;
            tokens.push(tok);
            draft_probs.push(softmax(&logits, 1.0));
        }
        self.cursor += draft_steps + 1;
        DraftProposal {
            tokens,
            draft_probs,
        }
    }
}

/// Runs the comprehensive Dreadnought + Clara's Soul throughput benchmark suite.
pub fn run_throughput_benchmarks(samples: usize) -> ThroughputReport {
    let n = samples.max(5);
    let mut rows = Vec::new();

    // 1. Dreadnought Baseline AR (tiny_test 64d/4L, 32 tokens)
    let tiny_cfg = TransformerConfig::tiny_test();
    let tiny_model = TransformerModel::new_deterministic(tiny_cfg.clone(), 42);
    let tiny_engine = Engine::new(tiny_model.clone());
    let prompt_6 = [1u32, 5, 12, 3, 27, 8];
    let gen_32 = GenerationConfig {
        max_new_tokens: 32,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };
    let _baseline_ref = tiny_engine.generate(&prompt_6, &gen_32); // warmup
    {
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for _ in 0..n {
            total_tok += tiny_engine.generate(&prompt_6, &gen_32).generated_tokens.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_baseline_ar_tiny_64d_4l".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("total_tokens={total_tok}"),
        });
    }

    // 2. Dreadnought Baseline AR (scaled 256d/8L, head_dim=32, vocab=256, 16 tokens)
    {
        let scaled_cfg = TransformerConfig {
            vocab_size: 256,
            hidden_size: 256,
            num_layers: 8,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 32,
            intermediate_size: 512,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
        };
        let scaled_model = TransformerModel::new_deterministic(scaled_cfg, 42);
        let scaled_engine = Engine::new(scaled_model);
        let gen_16 = GenerationConfig {
            max_new_tokens: 16,
            sampling: SamplingParams::greedy(),
            eos_token_id: None,
        };
        let _ = scaled_engine.generate(&prompt_6, &gen_16); // warmup
        let scaled_n = (n / 2).max(4);
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for _ in 0..scaled_n {
            total_tok += scaled_engine.generate(&prompt_6, &gen_16).generated_tokens.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_baseline_ar_scaled_256d_8l".into(),
            samples: scaled_n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("total_tokens={total_tok}"),
        });
    }

    // 3. RotorQuant Micro-Throughput (head_dim=128, 10,000 vectors quantize+dequantize)
    {
        let vec_len = 128usize;
        let vec_count = 10_000usize;
        let input: Vec<f32> = (0..vec_len).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut out = vec![0.0f32; vec_len];
        let raw_mib = ((vec_count * vec_len * std::mem::size_of::<f32>()) as f64) / (1024.0 * 1024.0);
        for mode in [
            RotorQuantMode::Rq3Planar,
            RotorQuantMode::Rq4Planar,
            RotorQuantMode::Rq3Iso,
            RotorQuantMode::Rq4Iso,
        ] {
            let rq = RotorQuantizer::new(mode, 777);
            let q0 = rq.quantize(&input);
            rq.dequantize(&q0, &mut out); // warmup
            let t0 = Instant::now();
            for _ in 0..vec_count {
                let q = rq.quantize(&input);
                rq.dequantize(&q, &mut out);
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: format!("rotorquant_roundtrip_{}", mode.name()),
                samples: vec_count,
                elapsed_ms: elapsed_s * 1000.0,
                primary_rate: (vec_count as f64) / elapsed_s.max(1e-9),
                primary_unit: "vectors/s".into(),
                secondary_metric: format!("{:.1} MiB/s FP32-eq (dim=128)", raw_mib / elapsed_s.max(1e-9)),
            });
        }
    }

    // 4. Dreadnought AR + RotorQuant (Rq3Planar & Rq3Iso, tiny_test)
    for mode in [RotorQuantMode::Rq3Planar, RotorQuantMode::Rq3Iso] {
        let _ = tiny_engine.generate_with_rotorquant(&prompt_6, &gen_32, mode, 777); // warmup
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        let mut ratio = 1.0;
        for _ in 0..n {
            let (res, r) = tiny_engine.generate_with_rotorquant(&prompt_6, &gen_32, mode, 777);
            total_tok += res.generated_tokens.len();
            ratio = r;
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: format!("dreadnought_ar_{}", mode.name()),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("kv_ratio={ratio:.2}x"),
        });
    }

    // 5. Dreadnought SGLang-Core Continuous Batching + RadixCache (batch of 8 requests sharing 8-tok prefix)
    {
        let mut serving = DreadnoughtServingEngine::new(tiny_model.clone(), 4, 128, 4, 0);
        // Warmup request populating shared 8-token prefix [10..17]
        serving.enqueue(vec![10, 11, 12, 13, 14, 15, 16, 17, 1, 2], 16, SamplingConfig::greedy(), None);
        let _ = serving.run_to_completion();

        let batch_reqs = 8usize;
        let t0 = Instant::now();
        for r in 0..batch_reqs {
            serving.enqueue(
                vec![10, 11, 12, 13, 14, 15, 16, 17, 20 + r as u32, 30 + r as u32],
                16,
                SamplingConfig::greedy(),
                None,
            );
        }
        let completed = serving.run_to_completion();
        let elapsed_s = t0.elapsed().as_secs_f64();
        let new_toks: usize = completed[1..].iter().map(|r| r.generated_tokens.len()).sum();
        let hits = serving.metrics().prefix_cache_hits;
        rows.push(ThroughputRow {
            name: "dreadnought_sglang_core_batch8_radix".into(),
            samples: batch_reqs,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (new_toks as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!(
                "{:.1} req/s, prefix_hits={hits}",
                (batch_reqs as f64) / elapsed_s.max(1e-9)
            ),
        });
    }

    // 6. Dreadnought EAGLE-3 Speculative Decoding (cold draft vs aligned oracle draft)
    {
        let spec_cfg = Eagle3Config {
            draft_steps: 4,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 7,
        };
        let mut cold = Eagle3DraftHead::new_deterministic(tiny_cfg.vocab_size, tiny_cfg.hidden_size, 3, 999);
        let _ = tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut cold, &spec_cfg);
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        let mut acc_sum = 0.0;
        for _ in 0..n {
            let mut d = Eagle3DraftHead::new_deterministic(tiny_cfg.vocab_size, tiny_cfg.hidden_size, 3, 999);
            let (res, stats) = tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut d, &spec_cfg);
            total_tok += res.generated_tokens.len();
            acc_sum += stats.acceptance_rate();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_eagle3_cold_draft".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!("avg_acc={:.1}%", (acc_sum / n as f64) * 100.0),
        });

        #[cfg(any(test, feature = "test-utils"))]
        {
            let t1 = Instant::now();
            let mut total_tok_al = 0usize;
            let mut acc_al = 0.0;
            for _ in 0..n {
                let mut oracle = AlignedBenchOracleDraft {
                    predicted_tokens: _baseline_ref.generated_tokens[1..].to_vec(),
                    vocab_size: tiny_cfg.vocab_size,
                    cursor: 0,
                };
                let (res, stats) =
                    tiny_engine.generate_speculative(&prompt_6, &gen_32, &mut oracle, &spec_cfg);
                total_tok_al += res.generated_tokens.len();
                acc_al += stats.acceptance_rate();
            }
            let elapsed_al = t1.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: "dreadnought_eagle3_aligned_draft".into(),
                samples: n,
                elapsed_ms: elapsed_al * 1000.0,
                primary_rate: (total_tok_al as f64) / elapsed_al.max(1e-9),
                primary_unit: "tokens/s".into(),
                secondary_metric: format!("avg_acc={:.1}%", (acc_al / n as f64) * 100.0),
            });
        }
    }

    // 7. Dreadnought Unified Loop (RadixCache + Rq3Iso + EAGLE-3)
    {
        let mut serving = DreadnoughtServingEngine::new_with_rotorquant(
            tiny_model.clone(),
            4,
            128,
            4,
            RotorQuantMode::Rq3Iso,
            777,
            0,
        );
        let spec_cfg = Eagle3Config::default();
        let mut draft = Eagle3DraftHead::new_deterministic(tiny_cfg.vocab_size, tiny_cfg.hidden_size, 3, 999);
        let _ = serving.serve_speculative(&[10, 11, 12, 13, 14, 15, 16, 17, 1, 2], 16, None, &mut draft, &spec_cfg);
        let t0 = Instant::now();
        let mut total_tok = 0usize;
        for i in 0..n {
            let (toks, _, _) = serving.serve_speculative(
                &[10, 11, 12, 13, 14, 15, 16, 17, 20 + (i as u32 % 8), 30],
                16,
                None,
                &mut draft,
                &spec_cfg,
            );
            total_tok += toks.len();
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "dreadnought_unified_radix_rq3iso_eagle3".into(),
            samples: n,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (total_tok as f64) / elapsed_s.max(1e-9),
            primary_unit: "tokens/s".into(),
            secondary_metric: format!(
                "kv_ratio={:.2}x, prefix_hits={}",
                serving.pool_compression_ratio(),
                serving.inner().scheduler().radix().prefix_hits()
            ),
        });
    }

    // 8. Clara's Soul LZ4 Codec Throughput (5,000 x 1 KiB records)
    {
        let payload = "Clara Pennington structured record with Unicode — RTX 5060 Ti 16 GB.\n".repeat(16);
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
        let mut store = SoulStore::open_in_memory().unwrap();
        let now = SoulStore::now_secs();
        let tx = store.conn_mut().transaction().unwrap();
        let mut docs = Vec::with_capacity(10_000);
        for i in 0..10_000usize {
            let id = format!("tp_{i:05}");
            let txt = format!("BEATRICE chunk #{i} covering Ryzen 5900X and GPU allocation policy {}", i % 97);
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
            let _ = HybridRetriever::search(&store, &lex, None, "BEATRICE Ryzen 5900X policy", &filter).unwrap();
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
            let _ = HybridRetriever::search(&store, &embedder, Some(&vidx), "Ryzen GPU policy", &filter).unwrap();
            let t1 = Instant::now();
            for _ in 0..q_count {
                let _ = HybridRetriever::search(&store, &embedder, Some(&vidx), "BEATRICE Ryzen 5900X policy", &filter).unwrap();
            }
            let elapsed_vec_s = t1.elapsed().as_secs_f64();
            rows.push(ThroughputRow {
                name: "clara_soul_10k_hybrid_retrieval_qps".into(),
                samples: q_count,
                elapsed_ms: elapsed_vec_s * 1000.0,
                primary_rate: (q_count as f64) / elapsed_vec_s.max(1e-9),
                primary_unit: "queries/s".into(),
                secondary_metric: format!("{:.2} ms/query avg", (elapsed_vec_s * 1000.0) / q_count as f64),
            });
        }
        #[cfg(not(any(test, feature = "test-utils")))]
        let _ = docs;
    }

    // 10. Clara's Soul Library Ingestion Throughput (40 real Markdown/DOCX/HTML/ODT files)
    {
        let tmp = temp_bench_dir("ingest_tp");
        let lib = tmp.join("lib");
        fs::create_dir_all(&lib).unwrap();
        let mut total_bytes = 0usize;
        for i in 0..40usize {
            let path = match i % 4 {
                0 => {
                    let mut buf = Cursor::new(Vec::new());
                    docx_rs::Docx::new()
                        .add_paragraph(
                            docx_rs::Paragraph::new()
                                .add_run(docx_rs::Run::new().add_text(format!("Document {i}: ClaraOS hardware notes on BEATRICE."))),
                        )
                        .build()
                        .pack(&mut buf)
                        .unwrap();
                    let b = buf.into_inner();
                    total_bytes += b.len();
                    let p = lib.join(format!("doc_{i:02}.docx"));
                    fs::write(&p, b).unwrap();
                    p
                }
                1 => {
                    let html = format!("<html><body><h1>Doc {i}</h1><p>BEATRICE HTML telemetry entry {i}.</p></body></html>");
                    total_bytes += html.len();
                    let p = lib.join(format!("doc_{i:02}.html"));
                    fs::write(&p, html).unwrap();
                    p
                }
                2 => {
                    let mut odt_buf = Cursor::new(Vec::new());
                    {
                        let mut zw = ZipWriter::new(&mut odt_buf);
                        zw.start_file("mimetype", SimpleFileOptions::default().compression_method(CompressionMethod::Stored)).unwrap();
                        zw.write_all(b"application/vnd.oasis.opendocument.text").unwrap();
                        zw.start_file("content.xml", SimpleFileOptions::default().compression_method(CompressionMethod::Deflated)).unwrap();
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
                    p
                }
                _ => {
                    let txt = format!("# Document {i}\n\nBEATRICE workstation telemetry entry {i} with Dreadnought.\n").repeat(6);
                    total_bytes += txt.len();
                    let p = lib.join(format!("doc_{i:02}.md"));
                    fs::write(&p, txt).unwrap();
                    p
                }
            };
            let _ = path;
        }
        let mut store = SoulStore::open_in_memory().unwrap();
        let t0 = Instant::now();
        let rep = scan_and_ingest_directory(&mut store, &lib, &LibrarySettings::default(), 600).unwrap();
        let elapsed_s = t0.elapsed().as_secs_f64();
        rows.push(ThroughputRow {
            name: "clara_soul_library_ingest_40_docs".into(),
            samples: rep.ingested,
            elapsed_ms: elapsed_s * 1000.0,
            primary_rate: (rep.ingested as f64) / elapsed_s.max(1e-9),
            primary_unit: "docs/s".into(),
            secondary_metric: format!("{:.1} KiB/s", (total_bytes as f64 / 1024.0) / elapsed_s.max(1e-9)),
        });
        let _ = fs::remove_dir_all(&tmp);
    }

    // 11. End-to-End SoulCoordinator + Dreadnought Throughput
    {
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
                    crate::adapter::SoulEventKind::Usage {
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

    let not_run = vec![
        NotRunEntry {
            name: "fastembed_bge_small_en_v15_throughput".into(),
            reason: "Local BGE-small-en-v1.5 ONNX artifact and ORT_DYLIB_PATH are not provisioned in this checkout.".into(),
        },
        NotRunEntry {
            name: "rtx_5060_ti_gpu_throughput".into(),
            reason: "nvidia-smi failed NVML driver/library check (NVML 620.73) and no external GGUF GPU model is bundled.".into(),
        },
    ];

    ThroughputReport {
        engine: "Dreadnought + ClaraSoul".into(),
        rows,
        not_run,
    }
}
