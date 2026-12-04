//! Programmatic diagnostic checks backing the desktop Diagnostics view and CLI.

use std::fs;
use std::io::{Cursor, Write};
use std::path::Path;

use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::kv::DenseKvCache;
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::{Eagle3DraftHead, Eagle3DraftModel};
use serde::{Deserialize, Serialize};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SoulEventKind,
};
use crate::codec::{decode_record, encode_record};
use crate::config::{resolve_library_dir, LibrarySettings, PersonaManager, SoulConfig};
use crate::embeddings::{EmbeddingMode, EmbeddingProvider, FastEmbedProvider, LexicalOnlyProvider};
use crate::library::{format_capability_matrix, scan_and_ingest_directory};
use crate::memory::ContextMessage;
use crate::retrieval::VectorIndex;
use crate::storage::SoulStore;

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
    let mut checks = Vec::new();

    // 1. Config & Library Dir resolution
    let cfg = SoulConfig::default();
    match cfg.validate().and_then(|_| resolve_library_dir(cfg.library_dir.as_deref())) {
        Ok(lib_dir) => checks.push(DiagnosticCheck {
            name: "config_and_library_dir".into(),
            status: CheckStatus::Pass,
            detail: format!("resolved library_dir={}", lib_dir.display()),
        }),
        Err(e) => checks.push(DiagnosticCheck {
            name: "config_and_library_dir".into(),
            status: CheckStatus::Fail,
            detail: e.to_string(),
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
    let mgr = PersonaManager::load(config_dir.to_path_buf(), &cfg.personality_file, cfg.inline_persona.clone());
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
    let html_supported = matrix
        .iter()
        .any(|m| m.format == "html" && m.supported);
    let odt_supported = matrix
        .iter()
        .any(|m| m.format == "odt" && m.supported);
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

    checks.push(run_html_odt_diagnostic_check());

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
    checks.push(run_safetensors_diagnostic_check());

    // 10. Dreadnought Pure-Rust Byte-Level BPE Tokenizer
    checks.push(run_bpe_tokenizer_diagnostic_check());

    DiagnosticsReport {
        engine: "Dreadnought + ClaraSoul".into(),
        checks,
    }
}

fn run_html_odt_diagnostic_check() -> DiagnosticCheck {
    let dir = std::env::temp_dir().join(format!(
        "clara_diag_html_odt_{}_{}",
        std::process::id(),
        SoulStore::now_secs()
    ));
    let _ = fs::remove_dir_all(&dir);
    if let Err(e) = fs::create_dir_all(&dir) {
        return DiagnosticCheck {
            name: "html_and_odt_extractors".into(),
            status: CheckStatus::Fail,
            detail: format!("failed to create temp dir: {e}"),
        };
    }

    let html_bytes = b"<html><head><style>body{color:red}</style><script>bad()</script></head>\
        <body><h1>Clara Hardware</h1><p>BEATRICE &mdash; 16 GB VRAM.</p></body></html>";
    let html_path = dir.join("diag.html");

    let mut odt_buf = Cursor::new(Vec::new());
    let odt_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
  xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
  <office:body><office:text>
    <text:h text:outline-level="1">ODT Check</text:h>
    <text:p>Dreadnought pure-Rust ODT ingestion ok.</text:p>
  </office:text></office:body>
</office:document-content>"#;
    let odt_res = (|| -> Result<Vec<u8>, String> {
        let mut zw = ZipWriter::new(&mut odt_buf);
        zw.start_file(
            "mimetype",
            SimpleFileOptions::default().compression_method(CompressionMethod::Stored),
        )
        .map_err(|e| e.to_string())?;
        zw.write_all(b"application/vnd.oasis.opendocument.text")
            .map_err(|e| e.to_string())?;
        zw.start_file(
            "content.xml",
            SimpleFileOptions::default().compression_method(CompressionMethod::Deflated),
        )
        .map_err(|e| e.to_string())?;
        zw.write_all(odt_xml.as_bytes()).map_err(|e| e.to_string())?;
        zw.finish().map_err(|e| e.to_string())?;
        Ok(odt_buf.into_inner())
    })();

    let check = match odt_res {
        Ok(odt_bytes) => {
            if let Err(e) = fs::write(&html_path, html_bytes).and_then(|_| fs::write(dir.join("diag.odt"), odt_bytes)) {
                DiagnosticCheck {
                    name: "html_and_odt_extractors".into(),
                    status: CheckStatus::Fail,
                    detail: format!("failed to write diagnostic fixtures: {e}"),
                }
            } else {
                match SoulStore::open_in_memory()
                    .map_err(|e| e.to_string())
                    .and_then(|mut store| {
                        scan_and_ingest_directory(&mut store, &dir, &LibrarySettings::default(), 500)
                            .map_err(|e| e.to_string())
                            .map(|rep| (store, rep))
                    }) {
                    Ok((store, rep)) => {
                        let html_chunks: i64 = store
                            .conn()
                            .query_row(
                                "SELECT COUNT(*) FROM document_chunks WHERE locator_json LIKE '%HtmlSection%'",
                                [],
                                |r| r.get(0),
                            )
                            .unwrap_or(0);
                        let odt_chunks: i64 = store
                            .conn()
                            .query_row(
                                "SELECT COUNT(*) FROM document_chunks WHERE locator_json LIKE '%OdtParagraph%'",
                                [],
                                |r| r.get(0),
                            )
                            .unwrap_or(0);
                        if rep.ingested == 2 && html_chunks > 0 && odt_chunks > 0 {
                            DiagnosticCheck {
                                name: "html_and_odt_extractors".into(),
                                status: CheckStatus::Pass,
                                detail: format!(
                                    "ingested={} html_chunks={} odt_chunks={}",
                                    rep.ingested, html_chunks, odt_chunks
                                ),
                            }
                        } else {
                            DiagnosticCheck {
                                name: "html_and_odt_extractors".into(),
                                status: CheckStatus::Fail,
                                detail: format!(
                                    "unexpected counts: ingested={} html_chunks={} odt_chunks={}",
                                    rep.ingested, html_chunks, odt_chunks
                                ),
                            }
                        }
                    }
                    Err(e) => DiagnosticCheck {
                        name: "html_and_odt_extractors".into(),
                        status: CheckStatus::Fail,
                        detail: e,
                    },
                }
            }
        }
        Err(e) => DiagnosticCheck {
            name: "html_and_odt_extractors".into(),
            status: CheckStatus::Fail,
            detail: format!("ODT fixture build failed: {e}"),
        },
    };

    let _ = fs::remove_dir_all(&dir);
    check
}

fn run_safetensors_diagnostic_check() -> DiagnosticCheck {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let model_bytes = model.to_safetensors_bytes();
    let reloaded_model = match TransformerModel::from_safetensors_bytes(cfg.clone(), &model_bytes) {
        Ok(m) => m,
        Err(e) => {
            return DiagnosticCheck {
                name: "dreadnought_safetensors_roundtrip".into(),
                status: CheckStatus::Fail,
                detail: format!("TransformerModel safetensors reload failed: {e}"),
            };
        }
    };

    let mut kv_a = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut kv_b = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let hash_a = fnv1a_logits_hash(&[model.forward_token(1, 0, &mut kv_a)]);
    let hash_b = fnv1a_logits_hash(&[reloaded_model.forward_token(1, 0, &mut kv_b)]);
    if hash_a != hash_b {
        return DiagnosticCheck {
            name: "dreadnought_safetensors_roundtrip".into(),
            status: CheckStatus::Fail,
            detail: format!("logits hash mismatch: 0x{hash_a:016x} != 0x{hash_b:016x}"),
        };
    }

    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let draft_bytes = draft.to_safetensors_bytes();
    let mut reloaded_draft =
        match Eagle3DraftHead::from_safetensors_bytes(cfg.vocab_size, cfg.hidden_size, 3, &draft_bytes, 999) {
            Ok(d) => d,
            Err(e) => {
                return DiagnosticCheck {
                    name: "dreadnought_safetensors_roundtrip".into(),
                    status: CheckStatus::Fail,
                    detail: format!("Eagle3DraftHead safetensors reload failed: {e}"),
                };
            }
        };
    let hidden = vec![vec![0.1f32; cfg.hidden_size]; 3];
    let p_a = draft.propose(1, &hidden, 3, 0.0);
    let p_b = reloaded_draft.propose(1, &hidden, 3, 0.0);
    if p_a.tokens != p_b.tokens {
        return DiagnosticCheck {
            name: "dreadnought_safetensors_roundtrip".into(),
            status: CheckStatus::Fail,
            detail: "Eagle3DraftHead proposal tokens diverged after reload".into(),
        };
    }

    DiagnosticCheck {
        name: "dreadnought_safetensors_roundtrip".into(),
        status: CheckStatus::Pass,
        detail: format!(
            "model={}B draft={}B logits_hash=0x{:016x} draft_tokens={:?}",
            model_bytes.len(),
            draft_bytes.len(),
            hash_a,
            p_a.tokens
        ),
    }
}

fn run_bpe_tokenizer_diagnostic_check() -> DiagnosticCheck {
    let tok = BpeTokenizer::default_byte_bpe();
    let sample = "Dreadnought pure-Rust BPE: RTX 5060 Ti 16 GB — café 🚀";
    let ids = tok.encode(sample);
    let decoded = tok.decode(&ids);
    let prose = "the quick brown fox jumps over the lazy dog and the other thing";
    let prose_tokens = tok.count_tokens(prose);
    if decoded == sample && tok.vocab_size() > 256 && prose_tokens < prose.len() {
        DiagnosticCheck {
            name: "dreadnought_bpe_tokenizer".into(),
            status: CheckStatus::Pass,
            detail: format!(
                "vocab={} sample_bytes={} -> {} tokens (prose {}B -> {} tokens)",
                tok.vocab_size(),
                sample.len(),
                ids.len(),
                prose.len(),
                prose_tokens
            ),
        }
    } else {
        DiagnosticCheck {
            name: "dreadnought_bpe_tokenizer".into(),
            status: CheckStatus::Fail,
            detail: format!(
                "BPE check failed: roundtrip_ok={} vocab={} prose_tokens={}/{}",
                decoded == sample,
                tok.vocab_size(),
                prose_tokens,
                prose.len()
            ),
        }
    }
}
