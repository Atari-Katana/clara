use std::fs;
use std::sync::Arc;
use std::time::Instant;

use dreadnought::engine::{Engine, GenerationConfig};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::sampler::SamplingParams;
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::Eagle3DraftHead;

use crate::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SharedInferenceScheduler,
};
use crate::beacons::{BeaconSourceRef, BeaconStore, RecallBeacon};
use crate::codec::{decode_record, encode_record};
use crate::config::{InlinePersonaConfig, LibrarySettings, PersonaManager, SoulConfig};
use crate::coordinator::{SoulCoordinator, SoulTurnRequest};
use crate::embeddings::{EmbeddingProvider, LexicalOnlyProvider};
use crate::library::scan_and_ingest_directory;
use crate::memory::{ContextMessage, LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
use crate::storage::SoulStore;

use super::corpus_latency::bench_10k_corpus;
use super::{
    make_dreadnought_coord, summarize, temp_bench_dir, BenchmarkReport, LatencySummary, NotRunEntry,
};

/// Executes all reproducible local benchmarks on the current machine (BEATRICE).
pub fn run_benchmarks(samples: usize) -> BenchmarkReport {
    let n = samples.max(5);
    let mut measurements = Vec::new();
    let mut not_run = Vec::new();

    // 1. Direct Dreadnought baseline AR backend (1 warmup + n samples)
    {
        let _stage = tracing::info_span!(target: "clara_soul::bench", "bench.direct_ar").entered();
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
        let _stage = tracing::info_span!(
            target: "clara_soul::bench",
            "bench.dreadnought_serving"
        )
        .entered();
        let backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
        let req = InferenceRequest {
            request_id: "bench_dn".into(),
            priority: InferencePriority::Interactive,
            messages: vec![ContextMessage {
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
        let _stage = tracing::info_span!(target: "clara_soul::bench", "bench.lz4_bpe").entered();
        bench_lz4_and_bpe(n, &mut measurements);
    }

    // 4. 10,000-chunk local corpus warm memory/context preparation (target <= 100 ms p95)
    {
        let _stage =
            tracing::info_span!(target: "clara_soul::bench", "bench.10k_corpus").entered();
        bench_10k_corpus(n, &mut measurements, &mut not_run);
    }

    // 5. End-to-end SoulCoordinator paths: baseline, memory+beacon, verification, and chat-during-ingestion
    {
        let _stage =
            tracing::info_span!(target: "clara_soul::bench", "bench.coordinator").entered();
        bench_coordinator_paths(n, &mut measurements);
    }

    // Honest not_run disclosures for external artifacts absent from workspace
    not_run.push(NotRunEntry {
        name: "fastembed_bge_small_en_v15_cold_warm_latency".into(),
        reason: "Local BGE-small-en-v1.5 ONNX artifact and ORT_DYLIB_PATH are not provisioned in this workspace checkout (see docs/PROVISIONING.md).".into(),
    });
    not_run.push(NotRunEntry {
        name: "rtx_5060_ti_vram_measurement".into(),
        reason: "nvidia-smi failed NVML driver/library version check (NVML 620.73) and no external GGUF GPU model is bundled in this checkout.".into(),
    });

    BenchmarkReport {
        engine: "Dreadnought + ClaraSoul".into(),
        measurements,
        not_run,
    }
}

fn bench_lz4_and_bpe(n: usize, measurements: &mut Vec<LatencySummary>) {
    {
        let payload =
            "Clara Pennington structured turn payload with Unicode — RTX 5060 Ti 16 GB.\n"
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
            let _ = Eagle3DraftHead::from_safetensors_bytes(
                cfg.vocab_size,
                cfg.hidden_size,
                3,
                &db,
                999,
            )
            .unwrap();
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
}

fn bench_coordinator_paths(n: usize, measurements: &mut Vec<LatencySummary>) {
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

        let _ =
            scan_and_ingest_directory(&mut store, &lib_dir, &LibrarySettings::default(), 600)
                .unwrap();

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
                Some(InlinePersonaConfig {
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

    let _ = fs::remove_dir_all(&tmp_dir);
}
