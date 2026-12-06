use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::kv::DenseKvCache;
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_spec::eagle3::{Eagle3DraftHead, Eagle3DraftModel, Eagle3HfConfig};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

use crate::config::{expand_home_path, LibrarySettings, SoulConfig};
use crate::library::scan_and_ingest_directory;
use crate::storage::SoulStore;

use super::{CheckStatus, DiagnosticCheck, DIAG_TEMP_COUNTER};

pub(super) fn run_default_inference_models_check(
    cfg: &SoulConfig,
    cfg_load_err: Option<&str>,
    llm_dir: Option<&Path>,
    draft_dir: Option<&Path>,
) -> DiagnosticCheck {
    let resolved_llm = resolve_diag_model_dir(
        llm_dir,
        "CLARA_LLM_DIR",
        cfg.inference.model_dir.as_deref(),
    );
    let resolved_draft = resolve_diag_model_dir(
        draft_dir,
        "CLARA_DRAFT_MODEL_DIR",
        cfg.inference.draft_model_dir.as_deref(),
    );

    let mut local_status = CheckStatus::Pass;
    let mut local_notes = Vec::new();
    match resolved_llm {
        Ok(Some(ref dir)) => {
            let cfg_ok = fs::read_to_string(dir.join("config.json"))
                .map_err(|e| e.to_string())
                .and_then(|s| TransformerConfig::from_hf_config_json(&s));
            let weights_res = validate_local_llm_weights(dir);
            let tok_ok = fs::metadata(dir.join("tokenizer.json"))
                .map(|m| m.is_file() && m.len() > 0)
                .unwrap_or(false);
            match (cfg_ok, weights_res, tok_ok) {
                (Ok(c), Ok(()), true) => local_notes.push(format!(
                    "local_llm=ready(L={},H={})",
                    c.num_layers, c.hidden_size
                )),
                (Err(e), _, _) => {
                    local_status = CheckStatus::Fail;
                    local_notes.push(format!("local_llm=invalid({e})"));
                }
                (_, Err(we), _) => {
                    local_status = CheckStatus::Fail;
                    local_notes.push(format!("local_llm=weights_invalid({we})"));
                }
                (_, Ok(()), false) => {
                    local_status = CheckStatus::Fail;
                    local_notes.push("local_llm=incomplete(tokenizer=false)".into());
                }
            }
        }
        Ok(None) => {}
        Err(e) => {
            local_status = CheckStatus::Fail;
            local_notes.push(format!("local_llm=invalid({e})"));
        }
    }
    match resolved_draft {
        Ok(Some(ref ddir)) => {
            let d_cfg_ok = fs::read_to_string(ddir.join("config.json"))
                .map_err(|e| e.to_string())
                .and_then(|s| Eagle3HfConfig::from_hf_config_json(&s));
            let d_weights_ok = fs::metadata(ddir.join("model.safetensors"))
                .map(|m| m.is_file() && m.len() > 0)
                .unwrap_or(false);
            match (d_cfg_ok, d_weights_ok) {
                (Ok(dc), true) => local_notes.push(format!(
                    "local_draft=ready(H={},dV={})",
                    dc.hidden_size, dc.draft_vocab_size
                )),
                (Err(e), _) => {
                    local_status = CheckStatus::Fail;
                    local_notes.push(format!("local_draft=invalid({e})"));
                }
                (_, false) => {
                    local_status = CheckStatus::Fail;
                    local_notes.push("local_draft=missing(model.safetensors)".into());
                }
            }
        }
        Ok(None) => {}
        Err(e) => {
            local_status = CheckStatus::Fail;
            local_notes.push(format!("local_draft=invalid({e})"));
        }
    }
    let local_suffix = if local_notes.is_empty() {
        String::new()
    } else {
        format!(" {}", local_notes.join(" "))
    };
    let inference_cfg_err = cfg_load_err
        .map(str::to_string)
        .or_else(|| cfg.validate().err().map(|e| e.to_string()));
    let cfg_err_suffix = inference_cfg_err
        .as_ref()
        .map(|e| format!(" config_error=({e})"))
        .unwrap_or_default();
    DiagnosticCheck {
        name: "default_inference_models".into(),
        status: if inference_cfg_err.is_none() {
            local_status
        } else {
            CheckStatus::Fail
        },
        detail: format!(
            "target={} (7.49 GiB BF16, budget<={} GiB) draft={} (416.7 MiB BF16, budget<={} MiB) rotorquant={}{}{}",
            cfg.inference.model_repo,
            cfg.inference.max_vram_gib,
            cfg.inference.draft_model_repo,
            cfg.inference.max_draft_vram_mib,
            cfg.inference.rotorquant_mode,
            local_suffix,
            cfg_err_suffix
        ),
    }
}

pub(super) fn validate_local_llm_weights(dir: &Path) -> Result<(), String> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = fs::read_to_string(&index_path)
            .map_err(|e| format!("model.safetensors.index.json unreadable: {e}"))?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .map_err(|e| format!("model.safetensors.index.json invalid JSON: {e}"))?;
        let weight_map = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .filter(|m| !m.is_empty())
            .ok_or_else(|| "model.safetensors.index.json missing non-empty weight_map".to_string())?;
        let mut shards = std::collections::BTreeSet::new();
        for shard_val in weight_map.values() {
            let shard_rel = shard_val
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    "model.safetensors.index.json has non-string or empty shard path".to_string()
                })?;
            let rel_path = Path::new(shard_rel);
            if !rel_path
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_)))
            {
                return Err(format!("unsafe shard path '{shard_rel}' in weight_map"));
            }
            shards.insert(shard_rel.to_string());
        }
        for shard_rel in shards {
            let shard_path = dir.join(&shard_rel);
            let meta = fs::metadata(&shard_path)
                .map_err(|_| format!("missing shard '{shard_rel}'"))?;
            if !meta.is_file() || meta.len() == 0 {
                return Err(format!("invalid or empty shard '{shard_rel}'"));
            }
        }
        return Ok(());
    }

    let single = dir.join("model.safetensors");
    let meta = fs::metadata(&single)
        .map_err(|_| "missing(model.safetensors)".to_string())?;
    if !meta.is_file() || meta.len() == 0 {
        return Err("empty_or_nonfile(model.safetensors)".to_string());
    }
    Ok(())
}

pub(super) fn resolve_diag_model_dir(
    explicit: Option<&Path>,
    env_var: &str,
    cfg_val: Option<&str>,
) -> Result<Option<PathBuf>, String> {
    if let Some(p) = explicit {
        return Ok(Some(p.to_path_buf()));
    }
    if let Ok(env_val) = std::env::var(env_var) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return expand_home_path(trimmed).map(Some).map_err(|e| e.to_string());
        }
    }
    if let Some(cfg) = cfg_val {
        let trimmed = cfg.trim();
        if !trimmed.is_empty() {
            return expand_home_path(trimmed).map(Some).map_err(|e| e.to_string());
        }
    }
    Ok(None)
}

pub(super) fn run_html_odt_diagnostic_check() -> DiagnosticCheck {
    let seq = DIAG_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "clara_diag_html_odt_{}_{}_{}",
        std::process::id(),
        SoulStore::now_secs(),
        seq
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
            if let Err(e) = fs::write(&html_path, html_bytes)
                .and_then(|_| fs::write(dir.join("diag.odt"), odt_bytes))
            {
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

pub(super) fn run_safetensors_diagnostic_check() -> DiagnosticCheck {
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

pub(super) fn run_bpe_tokenizer_diagnostic_check() -> DiagnosticCheck {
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

pub(super) fn run_cuda_diagnostic_check() -> DiagnosticCheck {
    #[cfg(feature = "cuda")]
    {
        match dreadnought::cuda::cuda_device_info(0) {
            Ok(info) => DiagnosticCheck {
                name: "cuda_gpu_acceleration".into(),
                status: CheckStatus::Pass,
                detail: format!(
                    "device='{}' sm={}.{} precision=BF16",
                    info.name, info.compute_capability.0, info.compute_capability.1
                ),
            },
            Err(err) => DiagnosticCheck {
                name: "cuda_gpu_acceleration".into(),
                status: CheckStatus::Warn,
                detail: format!("CUDA device unavailable ({err}); CPU fallback active"),
            },
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        DiagnosticCheck {
            name: "cuda_gpu_acceleration".into(),
            status: CheckStatus::Warn,
            detail: "built without --features cuda (CPU mode)".into(),
        }
    }
}
