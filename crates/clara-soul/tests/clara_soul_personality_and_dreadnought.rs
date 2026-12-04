use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use clara_soul::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, ScriptedTestBackend, SharedInferenceScheduler,
};
use clara_soul::config::{InlinePersonaConfig, PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulTurnRequest};
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::memory::MemoryScope;
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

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
            chat_prompt: None,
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

    assert!(out1.accepted_text.contains("Dreadnought"));
    assert!(out1.accepted_text.contains("rq3_iso"));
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
