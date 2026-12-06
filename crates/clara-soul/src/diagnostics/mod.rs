//! Programmatic diagnostic checks backing the desktop Diagnostics view and CLI.

mod checks;

#[cfg(test)]
mod tests;

use std::path::Path;
use std::sync::atomic::AtomicU64;

use dreadnought_rotorquant::Mode as RotorQuantMode;
use serde::{Deserialize, Serialize};

use crate::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SoulEventKind,
};
use crate::codec::{decode_record, encode_record};
use crate::config::{resolve_library_dir, PersonaManager, SoulConfig};
use crate::embeddings::{EmbeddingMode, EmbeddingProvider, FastEmbedProvider, LexicalOnlyProvider};
use crate::library::format_capability_matrix;
use crate::memory::ContextMessage;
use crate::retrieval::VectorIndex;
use crate::storage::SoulStore;

pub(super) static DIAG_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticCheck {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagnosticsReport {
    pub engine: String,
    pub checks: Vec<DiagnosticCheck>,
}

impl DiagnosticsReport {
    pub fn has_failures(&self) -> bool {
        self.checks.iter().any(|c| c.status == CheckStatus::Fail)
    }
}

/// Runs real programmatic health checks across storage, FTS5, LZ4 codec, personality,
/// library capability matrix, embeddings, USearch, and Dreadnought serving.
pub fn run_diagnostics(config_dir: &Path, model_dir: Option<&Path>) -> DiagnosticsReport {
    run_diagnostics_with_llm(config_dir, model_dir, None, None)
}

/// Runs programmatic diagnostics, optionally validating local Hugging Face LLM and EAGLE-3 draft
/// directories (`config.json`, weight files, and `tokenizer.json`) without loading gigabytes into RAM.
pub fn run_diagnostics_with_llm(
    config_dir: &Path,
    model_dir: Option<&Path>,
    llm_dir: Option<&Path>,
    draft_dir: Option<&Path>,
) -> DiagnosticsReport {
    let mut checks = Vec::new();

    // 1. Config & Library Dir resolution
    let toml_cfg_path = config_dir.join("clara-soul.toml");
    let cfg_load_err: Option<String>;
    let cfg = if toml_cfg_path.exists() {
        match SoulConfig::load_from_path(&toml_cfg_path) {
            Ok(c) => {
                cfg_load_err = None;
                c
            }
            Err(e) => {
                cfg_load_err = Some(e.to_string());
                SoulConfig::default()
            }
        }
    } else {
        cfg_load_err = None;
        SoulConfig::default()
    };
    let lib_dir_res = if let Some(ref err) = cfg_load_err {
        Err(err.clone())
    } else {
        cfg.validate()
            .and_then(|_| resolve_library_dir(cfg.library_dir.as_deref()))
            .map_err(|e| e.to_string())
    };
    match lib_dir_res {
        Ok(lib_dir) => checks.push(DiagnosticCheck {
            name: "config_and_library_dir".into(),
            status: CheckStatus::Pass,
            detail: format!("resolved library_dir={}", lib_dir.display()),
        }),
        Err(e) => checks.push(DiagnosticCheck {
            name: "config_and_library_dir".into(),
            status: CheckStatus::Fail,
            detail: e,
        }),
    }

    // 2. SQLite + Migrations + FTS5
    match SoulStore::open_in_memory() {
        Ok(store) => {
            let ver = store.schema_version().unwrap_or(0);
            let fts = store.check_fts5_available().unwrap_or(false);
            checks.push(DiagnosticCheck {
                name: "sqlite_fts5_storage".into(),
                status: if ver >= 2 && fts { CheckStatus::Pass } else { CheckStatus::Fail },
                detail: format!("schema_version={ver}, fts5_enabled={fts}"),
            });
        }
        Err(e) => checks.push(DiagnosticCheck {
            name: "sqlite_fts5_storage".into(),
            status: CheckStatus::Fail,
            detail: e.to_string(),
        }),
    }

    // 3. LZ4 Integrity Codec
    let sample = "Clara Pennington LZ4 diagnostic payload.\n".repeat(8);
    let (enc, _) = encode_record(1, 1, sample.as_bytes(), 32, false);
    match decode_record(&enc, 1024 * 1024) {
        Ok((dec, _)) if dec.payload == sample.as_bytes() => checks.push(DiagnosticCheck {
            name: "lz4_integrity_codec".into(),
            status: CheckStatus::Pass,
            detail: format!("logical={}B -> stored={}B", sample.len(), enc.len()),
        }),
        Ok(_) => checks.push(DiagnosticCheck {
            name: "lz4_integrity_codec".into(),
            status: CheckStatus::Fail,
            detail: "round-trip payload mismatch".into(),
        }),
        Err(e) => checks.push(DiagnosticCheck {
            name: "lz4_integrity_codec".into(),
            status: CheckStatus::Fail,
            detail: e.to_string(),
        }),
    }

    // 4. Personality Manager
    let mgr = PersonaManager::load(
        config_dir.to_path_buf(),
        &cfg.personality_file,
        cfg.inline_persona.clone(),
    );
    let snap = mgr.snapshot();
    checks.push(DiagnosticCheck {
        name: "personality_manager".into(),
        status: if mgr.last_error().is_none() {
            CheckStatus::Pass
        } else {
            CheckStatus::Warn
        },
        detail: format!(
            "active='{}' rev={} source='{}' err={:?}",
            snap.name,
            &snap.revision_hash[..12],
            snap.source_label,
            mgr.last_error()
        ),
    });

    // 5. Embeddings provisioning check (honest lexical fallback when ONNX model absent)
    let embedder: Box<dyn EmbeddingProvider> = match model_dir {
        Some(dir) => match FastEmbedProvider::from_provisioned_dir(dir, cfg.embeddings.intra_threads, "chk1") {
            Ok(p) => Box::new(p),
            Err(e) => Box::new(LexicalOnlyProvider::new(e.to_string(), "chk1")),
        },
        None => Box::new(LexicalOnlyProvider::new(
            "no local BGE-small-en-v1.5 ONNX directory provisioned; FTS5 lexical retrieval active",
            "chk1",
        )),
    };
    match embedder.mode() {
        EmbeddingMode::NeuralFastEmbed => checks.push(DiagnosticCheck {
            name: "embeddings_fastembed".into(),
            status: CheckStatus::Pass,
            detail: format!("neural active: {}", embedder.space_id().space_key()),
        }),
        EmbeddingMode::HttpNeural => checks.push(DiagnosticCheck {
            name: "embeddings_fastembed".into(),
            status: CheckStatus::Pass,
            detail: format!("http neural active: {}", embedder.space_id().space_key()),
        }),
        EmbeddingMode::LexicalOnly { reason } => checks.push(DiagnosticCheck {
            name: "embeddings_fastembed".into(),
            status: CheckStatus::Warn,
            detail: format!("lexical_only: {reason}"),
        }),
        #[cfg(any(test, feature = "test-utils"))]
        EmbeddingMode::TestNeuralOnly => checks.push(DiagnosticCheck {
            name: "embeddings_fastembed".into(),
            status: CheckStatus::Warn,
            detail: "test neural embedder active".into(),
        }),
    }

    // 6. USearch VectorIndex native binding check
    let test_space = crate::embeddings::EmbeddingSpaceId::bge_small_en_v15("chk1");
    match VectorIndex::new(test_space) {
        Ok(_) => checks.push(DiagnosticCheck {
            name: "usearch_vector_index".into(),
            status: CheckStatus::Pass,
            detail: format!("usearch v{} cosine f32 ready", usearch::version()),
        }),
        Err(e) => checks.push(DiagnosticCheck {
            name: "usearch_vector_index".into(),
            status: CheckStatus::Fail,
            detail: e.to_string(),
        }),
    }

    // 7. Library extractors (honest matrix + live HTML/ODT extraction verification)
    let matrix = format_capability_matrix();
    let enabled_formats: Vec<&str> = matrix
        .iter()
        .filter(|m| m.supported)
        .map(|m| m.format.as_str())
        .collect();
    let html_supported = matrix.iter().any(|m| m.format == "html" && m.supported);
    let odt_supported = matrix.iter().any(|m| m.format == "odt" && m.supported);
    let ocr_unsupported = matrix
        .iter()
        .any(|m| m.format.contains("OCR") && !m.supported);
    checks.push(DiagnosticCheck {
        name: "library_extractors".into(),
        status: if html_supported && odt_supported && ocr_unsupported {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        detail: format!("supported formats: {}", enabled_formats.join(", ")),
    });

    checks.push(checks::run_html_odt_diagnostic_check());

    // 8. Dreadnought Serving Backend (BpeTokenizer + RadixCache + RotorQuant Rq3Iso + EAGLE-3 streaming)
    let backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
    let vocab_size = backend.tokenizer().vocab_size();
    let mut delta_events = 0usize;
    let mut saw_reasoning_meta = false;
    let resp = backend.infer_streaming(
        &InferenceRequest {
            request_id: "diag_req".into(),
            priority: InferencePriority::Interactive,
            messages: vec![ContextMessage {
                role: "user".into(),
                content: "Diagnostic check for Dreadnought.".into(),
            }],
            max_new_tokens: 6,
            temperature: 0.0,
            cancellation: CancellationToken::new(),
        },
        &mut |ev| match ev {
            SoulEventKind::TextDelta(_) => delta_events += 1,
            SoulEventKind::ReasoningMeta(_) => saw_reasoning_meta = true,
            _ => {}
        },
    );
    match resp {
        Ok(r) => checks.push(DiagnosticCheck {
            name: "dreadnought_serving_backend".into(),
            status: if r.exact_token_counts && saw_reasoning_meta {
                CheckStatus::Pass
            } else {
                CheckStatus::Warn
            },
            detail: format!(
                "backend={} vocab={} deltas={} tokens={} exact={} ttft_ms={:.2} kv_ratio={:.2}x total_ms={:.2}",
                r.backend,
                vocab_size,
                delta_events,
                r.completion_tokens,
                r.exact_token_counts,
                r.ttft_ms,
                r.kv_compression_ratio.unwrap_or(1.0),
                r.total_ms
            ),
        }),
        Err(e) => checks.push(DiagnosticCheck {
            name: "dreadnought_serving_backend".into(),
            status: CheckStatus::Fail,
            detail: e.to_string(),
        }),
    }

    // 9. Dreadnought Pure-Rust Safetensors Round-Trip (TransformerModel + Eagle3DraftHead)
    checks.push(checks::run_safetensors_diagnostic_check());

    // 10. Dreadnought Pure-Rust Byte-Level BPE Tokenizer
    checks.push(checks::run_bpe_tokenizer_diagnostic_check());

    // 11. Default Hugging Face target LLM (<16 GB VRAM) + EAGLE-3 draft model (<1 GB VRAM)
    checks.push(checks::run_default_inference_models_check(
        &cfg,
        cfg_load_err.as_deref(),
        llm_dir,
        draft_dir,
    ));

    // 12. Native CUDA + cuBLAS BF16 GPU acceleration status
    checks.push(checks::run_cuda_diagnostic_check());

    DiagnosticsReport {
        engine: "Dreadnought + ClaraSoul".into(),
        checks,
    }
}
