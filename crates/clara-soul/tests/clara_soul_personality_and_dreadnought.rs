use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "test-utils")]
use clara_soul::adapter::ScriptedTestBackend;
use clara_soul::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, SharedInferenceScheduler, SoulEventKind,
};
use clara_soul::config::{InlinePersonaConfig, PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulTurnRequest};
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::memory::MemoryScope;
use clara_soul::storage::SoulStore;
use dreadnought::engine::fnv1a_logits_hash;
use dreadnought::kv::{DenseKvCache, KvCache};
use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::serving::PagedKvAdapter;
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_core::kv_cache::{PageConfig, PagedKvPool, PagedSequenceView, SequenceKvState};
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::{Eagle3DraftHead, Eagle3DraftModel};

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("clara_dn_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn end_to_end_soul_coordinator_with_dreadnought_rotorquant_radix_and_eagle3() {
    let dir = temp_dir("dreadnought_e2e");
    let lib_dir = dir.join("library");
    fs::create_dir_all(&lib_dir).unwrap();
    fs::write(
        lib_dir.join("beaver.md"),
        "# BEATRICE\nCPU embeddings via fastembed; Dreadnought RotorQuant Rq3Iso + EAGLE-3.\n",
    )
    .unwrap();

    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "basic".into();
    let store = SoulStore::open(&dir.join("soul.db")).unwrap();

    // Preserve inline migration overrides when no personality.toml is present yet
    let persona = PersonaManager::load(
        dir.clone(),
        "personality.toml",
        Some(InlinePersonaConfig {
            name: Some("Clara Pennington".into()),
            biography: Some("Migrated biography preserved".into()),
            chat_prompt: Some("You are Clara Pennington.".into()),
            cognitive_prompt: None,
        }),
    );
    assert_eq!(persona.snapshot().biography, "Migrated biography preserved");
    assert!(!persona.snapshot().can_grant_authority());

    let backend = Arc::new(DreadnoughtInferenceBackend::new(
        RotorQuantMode::Rq3Iso,
        42,
        777,
    ));
    let scheduler = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder = Arc::new(LexicalOnlyProvider::new("e2e lexical", "chk1"));
    let coord = SoulCoordinator::new(cfg, store, persona, embedder, None, scheduler);

    let scan = coord.refresh_library(&lib_dir, None).unwrap();
    assert_eq!(scan.ingested, 1);

    // Turn 1 runs through Dreadnought (RadixCache + RotorQuant Rq3Iso + EAGLE-3)
    let out1 = coord
        .handle_turn(SoulTurnRequest {
            session_id: "desktop_main".into(),
            request_id: "req_1".into(),
            turn_id: "turn_1".into(),
            user_message: "What does Dreadnought report about BEATRICE?".into(),
            allowed_scopes: vec![MemoryScope::Personal, MemoryScope::Operational],
            active_project: None,
            is_nvsr_fiction: false,
            max_output_tokens: 12,
            cancellation: CancellationToken::new(),
            operational_evidence: Vec::new(),
        })
        .unwrap();

    assert!(!out1.accepted_text.is_empty());
    assert!(!out1.accepted_text.contains("[Dreadnought mode="));
    assert!(out1.events.iter().any(|e| match &e.kind {
        SoulEventKind::ReasoningMeta(meta) => {
            meta.contains("Dreadnought") && meta.contains("rq3_iso")
        }
        _ => false,
    }));
    assert!(out1.events.iter().any(|e| matches!(
        e.kind,
        SoulEventKind::Usage {
            exact: true,
            completion_tokens,
            ..
        } if completion_tokens > 0
    )));
    assert_eq!(out1.voice_eligible_text.as_deref(), Some(out1.accepted_text.as_str()));
    assert!(out1.context_manifest.long_term_tokens > 0);
    assert!(!out1.events.is_empty());

    // Turn 2 shares session & system prefix -> RadixCache hits increase inside Dreadnought!
    let out2 = coord
        .handle_turn(SoulTurnRequest {
            session_id: "desktop_main".into(),
            request_id: "req_2".into(),
            turn_id: "turn_2".into(),
            user_message: "Confirm RotorQuant compression status.".into(),
            allowed_scopes: vec![MemoryScope::Personal, MemoryScope::Operational],
            active_project: None,
            is_nvsr_fiction: false,
            max_output_tokens: 12,
            cancellation: CancellationToken::new(),
            operational_evidence: Vec::new(),
        })
        .unwrap();
    assert!(out2.context_manifest.short_term_tokens > 0);

    let ui = coord.ui_state();
    assert_eq!(ui.documents.len(), 1);
    assert!(ui.total_scheduler_dispatches >= 2);
    assert!(ui.last_storage_error.is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dreadnought_safetensors_model_and_eagle3_roundtrip_bit_identical() {
    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let model_bytes = model.to_safetensors_bytes();
    let reloaded_model = TransformerModel::from_safetensors_bytes(cfg.clone(), &model_bytes).unwrap();

    let mut kv_orig = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut kv_reloaded = DenseKvCache::new(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim);
    let mut logits_orig = Vec::new();
    let mut logits_reloaded = Vec::new();
    for (pos, tok) in [1u32, 5, 12, 3, 27].into_iter().enumerate() {
        logits_orig.push(model.forward_token(tok, pos, &mut kv_orig));
        logits_reloaded.push(reloaded_model.forward_token(tok, pos, &mut kv_reloaded));
    }
    assert_eq!(logits_orig, logits_reloaded);
    assert_eq!(
        fnv1a_logits_hash(&logits_orig),
        fnv1a_logits_hash(&logits_reloaded)
    );

    let mut draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
    let draft_bytes = draft.to_safetensors_bytes();
    let mut reloaded_draft =
        Eagle3DraftHead::from_safetensors_bytes(cfg.vocab_size, cfg.hidden_size, 3, &draft_bytes, 999)
            .unwrap();
    let fused_hidden = vec![vec![0.25f32; cfg.hidden_size]; 3];
    let p1 = draft.propose(7, &fused_hidden, 4, 0.0);
    let p2 = reloaded_draft.propose(7, &fused_hidden, 4, 0.0);
    assert_eq!(p1.tokens, p2.tokens);
    assert_eq!(p1.draft_probs, p2.draft_probs);
}

#[test]
fn dreadnought_bpe_tokenizer_encode_decode_and_token_counts() {
    let tok = BpeTokenizer::default_byte_bpe();
    assert!(tok.vocab_size() > 256);

    let samples = [
        "",
        "Dreadnought pure-Rust LLM inference on BEATRICE.",
        "RTX 5060 Ti 16 GB — café 🚀 日本語\n\tindented",
    ];
    for sample in samples {
        let ids = tok.encode(sample);
        assert_eq!(tok.count_tokens(sample), ids.len());
        assert_eq!(tok.decode(&ids), sample);
    }

    let prose = "the quick brown fox jumps over the lazy dog and the other thing";
    assert!(tok.count_tokens(prose) < prose.len());
}

#[test]
fn dreadnought_paged_kv_adapter_truncate_and_clear_without_panic() {
    let cfg = PageConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 2,
        page_size: 2,
        max_pages: 4,
    };
    let mut pool = PagedKvPool::new_dense(cfg);
    let mut seq = SequenceKvState::new();
    {
        let mut view = PagedSequenceView {
            seq: &mut seq,
            pool: &mut pool,
        };
        let mut adapter = PagedKvAdapter::new(&mut view);
        adapter.append(0, &[1.0, 2.0], &[3.0, 4.0]);
        adapter.append(0, &[5.0, 6.0], &[7.0, 8.0]);
        adapter.append(0, &[9.0, 10.0], &[11.0, 12.0]);
        assert_eq!(adapter.seq_len(), 3);

        adapter.truncate(1);
        assert_eq!(adapter.seq_len(), 1);
        let mut out_k = Vec::new();
        let mut out_v = Vec::new();
        adapter.read_layer(0, &mut out_k, &mut out_v);
        assert_eq!(out_k, vec![1.0, 2.0]);
        assert_eq!(out_v, vec![3.0, 4.0]);

        adapter.clear();
        assert_eq!(adapter.seq_len(), 0);
    }
    assert_eq!(pool.used_pages(), 0);
}

#[cfg(feature = "test-utils")]
#[test]
fn strict_mode_never_leaks_rejected_draft_to_voice_or_accepted_memory() {
    let dir = temp_dir("strict_voice");
    let mut cfg = SoulConfig::default();
    cfg.verification.mode = "strict".into();

    let store = SoulStore::open_in_memory().unwrap();
    let backend = Arc::new(ScriptedTestBackend::new(
        4096,
        vec![
            Ok("SECRET_UNVERIFIED_DRAFT: I saved your file using forged_ref.".into()),
            Ok(r#"[{"claim_text":"I saved your file","question":"Saved?","cited_source_id":"forged_ref","operational_target":"notes.txt"}]"#.into()),
        ],
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder = Arc::new(LexicalOnlyProvider::new("test", "chk1"));
    let coord = SoulCoordinator::new(
        cfg,
        store,
        PersonaManager::load(dir.clone(), "personality.toml", None),
        embedder,
        None,
        sched,
    );

    let out = coord
        .handle_turn(SoulTurnRequest {
            session_id: "s_strict".into(),
            request_id: "req_s1".into(),
            turn_id: "turn_s1".into(),
            user_message: "Did you save notes.txt?".into(),
            allowed_scopes: vec![MemoryScope::Personal],
            active_project: None,
            is_nvsr_fiction: false,
            max_output_tokens: 64,
            cancellation: CancellationToken::new(),
            operational_evidence: Vec::new(),
        })
        .unwrap();

    assert!(out.draft_rejected);
    assert!(!out.accepted_text.contains("SECRET_UNVERIFIED_DRAFT"));
    let voice = out.voice_eligible_text.unwrap();
    assert!(!voice.contains("SECRET_UNVERIFIED_DRAFT"));
    assert!(!voice.contains("internal_test_reasoning_channel"));

    let _ = fs::remove_dir_all(&dir);
}
