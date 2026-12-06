use std::fs;
use std::path::{Path, PathBuf};

use super::paths::{expand_home_path_with_home, safe_join_relative, MAX_PROMPT_BYTES};
use super::persona::compute_persona_hash;
use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "clara_soul_cfg_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn config_validation_rejects_zero_and_gpu_embeddings() {
    let mut cfg = SoulConfig::default();
    assert!(cfg.validate().is_ok());

    cfg.memory.recent_turn_limit = 0;
    assert!(cfg.validate().is_err());

    let mut cfg2 = SoulConfig::default();
    cfg2.embeddings.device = "cuda".to_string();
    assert!(cfg2.validate().is_err());

    let mut cfg3 = SoulConfig::default();
    cfg3.embeddings.download_on_first_chat = true;
    assert!(cfg3.validate().is_err());

    let mut cfg4 = SoulConfig::default();
    cfg4.inference.model_repo.clear();
    assert!(cfg4.validate().is_err());

    let mut cfg5 = SoulConfig::default();
    cfg5.inference.max_draft_vram_mib = 0;
    assert!(cfg5.validate().is_err());
}

#[test]
fn inference_settings_defaults_and_backward_compatible_toml() {
    let def = SoulConfig::default();
    assert_eq!(def.inference.model_repo, "Qwen/Qwen3-4B-Instruct-2507");
    assert_eq!(
        def.inference.draft_model_repo,
        "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3"
    );
    assert_eq!(def.inference.max_vram_gib, 16);
    assert_eq!(def.inference.max_draft_vram_mib, 1024);

    // Legacy TOML without [soul.inference] still parses with default Hugging Face models
    let legacy_toml = r#"
[soul]
enabled = true
personality_file = "personality.toml"

[soul.memory]
recent_turn_limit = 24
active_window_hours = 72
retrieval_candidates = 32
retrieval_results = 8

[soul.library]
enabled = true
watch = true
reconcile_seconds = 60
max_file_mib = 16
max_extracted_mib = 64
workers = 1

[soul.embeddings]
provider = "fastembed"
model = "bge-small-en-v1.5"
device = "cpu"
intra_threads = 2
download_on_first_chat = false

[soul.compression]
codec = "lz4"
retain_original_information = true

[soul.verification]
mode = "adaptive"
max_claims = 8
max_model_calls = 12
max_repair_attempts = 1
deadline_seconds = 45

[soul.beacons]
enabled = true
max_selected = 4
max_total_tokens = 256
max_expansion_depth = 1
"#;
    let parsed = SoulConfig::from_toml_str(legacy_toml).unwrap();
    assert_eq!(parsed.inference, def.inference);
}

#[test]
fn library_dir_precedence_and_tilde_expansion() {
    let home = std::env::var("HOME").unwrap();
    // Save/restore env var cleanly
    let prev = std::env::var("CLARA_LIBRARY_DIR").ok();
    unsafe { std::env::remove_var("CLARA_LIBRARY_DIR") };
    assert_eq!(
        resolve_library_dir(None).unwrap(),
        PathBuf::from(&home).join("claraos/library")
    );
    assert_eq!(
        resolve_library_dir(Some("~/custom_lib")).unwrap(),
        PathBuf::from(&home).join("custom_lib")
    );
    unsafe { std::env::set_var("CLARA_LIBRARY_DIR", "~/env_lib") };
    assert_eq!(
        resolve_library_dir(Some("~/custom_lib")).unwrap(),
        PathBuf::from(&home).join("env_lib")
    );
    match prev {
        Some(v) => unsafe { std::env::set_var("CLARA_LIBRARY_DIR", v) },
        None => unsafe { std::env::remove_var("CLARA_LIBRARY_DIR") },
    }
}

#[test]
fn persona_atomic_save_reload_and_last_good_fallback() {
    let dir = temp_dir("persona");
    let mut mgr = PersonaManager::load(dir.clone(), "personality.toml", None);
    assert_eq!(mgr.snapshot().name, "Clara Pennington");
    assert!(!mgr.snapshot().can_grant_authority());

    let file = PersonalityFile {
        schema_version: 1,
        name: "Clara Pennington".to_string(),
        biography: "Observant collaborator".to_string(),
        chat_prompt_file: "personas/clara/chat.md".to_string(),
        cognitive_prompt_file: "personas/clara/cognitive.md".to_string(),
        style: PersonaStyle::default(),
    };
    let snap1 = mgr
        .save_and_reload(&file, "Chat v1 prompt", "Cognitive v1 prompt")
        .unwrap();
    assert_eq!(snap1.chat_prompt, "Chat v1 prompt");

    // Corrupt personality.toml externally -> reload fails but keeps snap1 intact
    fs::write(dir.join("personality.toml"), "not valid = [toml").unwrap();
    assert!(mgr.reload().is_err());
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);
    assert_eq!(mgr.snapshot().chat_prompt, "Chat v1 prompt");

    // Missing prompt file -> reload fails and preserves snap1
    let bad_toml = r#"
schema_version = 1
name = "Clara Pennington"
biography = "Bio"
chat_prompt_file = "personas/clara/missing.md"
cognitive_prompt_file = "personas/clara/cognitive.md"
"#;
    fs::write(dir.join("personality.toml"), bad_toml).unwrap();
    assert!(mgr.reload().is_err());
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn atomic_write_bytes_single_segment_relative_and_concurrent() {
    if std::env::var_os("CLARA_SINGLE_SEG_CHILD").is_some() {
        atomic_write_bytes(Path::new("rel_cfg.toml"), b"single_segment_ok").unwrap();
        return;
    }

    let dir = temp_dir("atomic_rel_concurrent");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .env("CLARA_SINGLE_SEG_CHILD", "1")
        .current_dir(&dir)
        .args([
            "--exact",
            "config::tests::atomic_write_bytes_single_segment_relative_and_concurrent",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    assert_eq!(
        fs::read(dir.join("rel_cfg.toml")).unwrap(),
        b"single_segment_ok"
    );

    let shared_target = dir.join("concurrent.toml");
    let handles: Vec<_> = (0..8)
        .map(|idx| {
            let target = shared_target.clone();
            std::thread::spawn(move || {
                for iter in 0..10 {
                    let payload = format!("worker={idx}:iter={iter}\n");
                    atomic_write_bytes(&target, payload.as_bytes()).unwrap();
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let final_content = fs::read_to_string(&shared_target).unwrap();
    assert!(final_content.starts_with("worker=") && final_content.ends_with('\n'));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn persona_save_and_reload_rejects_empty_prompts_and_invalid_paths_without_corrupting_disk() {
    let dir = temp_dir("persona_guard");
    let mut mgr = PersonaManager::load(dir.clone(), "personality.toml", None);

    let valid_file = PersonalityFile {
        schema_version: 1,
        name: "Clara Pennington".to_string(),
        biography: "Observant collaborator".to_string(),
        chat_prompt_file: "personas/clara/chat.md".to_string(),
        cognitive_prompt_file: "personas/clara/cognitive.md".to_string(),
        style: PersonaStyle::default(),
    };
    let snap1 = mgr
        .save_and_reload(&valid_file, "Valid chat v1", "Valid cognitive v1")
        .unwrap();

    // Empty or whitespace-only prompts must fail before touching on-disk files.
    assert!(matches!(
        mgr.save_and_reload(&valid_file, "   \n", "Valid cognitive v2"),
        Err(ConfigError::Validation(_))
    ));
    assert!(matches!(
        mgr.save_and_reload(&valid_file, "Valid chat v2", ""),
        Err(ConfigError::Validation(_))
    ));
    assert_eq!(
        fs::read_to_string(dir.join("personas/clara/chat.md")).unwrap(),
        "Valid chat v1"
    );
    assert_eq!(
        fs::read_to_string(dir.join("personas/clara/cognitive.md")).unwrap(),
        "Valid cognitive v1"
    );
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);

    // Same path for chat and cognitive prompts must be rejected before writing.
    let mut same_paths = valid_file.clone();
    same_paths.cognitive_prompt_file = valid_file.chat_prompt_file.clone();
    assert!(matches!(
        mgr.save_and_reload(&same_paths, "Chat", "Cog"),
        Err(ConfigError::Validation(_))
    ));

    // safe_join_relative rejects empty, '.', trailing slash, absolute, and '..' escapes.
    assert!(matches!(
        safe_join_relative(&dir, ""),
        Err(ConfigError::PathSecurity(_))
    ));
    assert!(matches!(
        safe_join_relative(&dir, "."),
        Err(ConfigError::PathSecurity(_))
    ));
    assert!(matches!(
        safe_join_relative(&dir, "./"),
        Err(ConfigError::PathSecurity(_))
    ));
    assert!(matches!(
        safe_join_relative(&dir, "personas/"),
        Err(ConfigError::PathSecurity(_))
    ));
    assert!(matches!(
        safe_join_relative(&dir, "../escape.md"),
        Err(ConfigError::PathSecurity(_))
    ));
    assert!(matches!(
        safe_join_relative(&dir, "/etc/passwd"),
        Err(ConfigError::PathSecurity(_))
    ));

    // Oversized personality.toml is rejected via metadata size check before full read.
    fs::write(dir.join("personality.toml"), "x".repeat(MAX_PROMPT_BYTES + 1)).unwrap();
    assert!(matches!(mgr.reload(), Err(ConfigError::Validation(_))));
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_validation_rejects_invalid_personality_file_and_empty_model_dirs() {
    for bad_pf in ["", "   ", ".", "./", "../secret.toml", "/abs.toml", "dir/"] {
        let cfg = SoulConfig {
            personality_file: bad_pf.to_string(),
            ..Default::default()
        };
        assert!(
            cfg.validate().is_err(),
            "expected personality_file '{bad_pf}' to be rejected"
        );
    }

    let mut cfg_empty_model = SoulConfig::default();
    cfg_empty_model.inference.model_dir = Some("   ".to_string());
    assert!(cfg_empty_model.validate().is_err());

    let mut cfg_empty_draft = SoulConfig::default();
    cfg_empty_draft.inference.draft_model_dir = Some(String::new());
    assert!(cfg_empty_draft.validate().is_err());
}

#[test]
fn persona_reload_tracks_last_error_and_save_rejects_oversized_manifest_before_writing() {
    let dir = temp_dir("persona_reload_err_and_oversized");
    let mut mgr = PersonaManager::load(dir.clone(), "personality.toml", None);
    assert!(mgr.last_error().is_some());

    let valid_file = PersonalityFile {
        schema_version: 1,
        name: "Clara Pennington".to_string(),
        biography: "Observant collaborator".to_string(),
        chat_prompt_file: "personas/clara/chat.md".to_string(),
        cognitive_prompt_file: "personas/clara/cognitive.md".to_string(),
        style: PersonaStyle::default(),
    };
    let snap1 = mgr
        .save_and_reload(&valid_file, "Chat v1", "Cognitive v1")
        .unwrap();
    assert_eq!(mgr.last_error(), None);

    let original_toml = fs::read_to_string(dir.join("personality.toml")).unwrap();

    // Oversized serialized PersonalityFile must fail before touching any on-disk files.
    let mut oversized_file = valid_file.clone();
    oversized_file.biography = "b".repeat(MAX_PROMPT_BYTES + 1);
    assert!(matches!(
        mgr.save_and_reload(&oversized_file, "Chat v2", "Cognitive v2"),
        Err(ConfigError::Validation(_))
    ));
    assert_eq!(
        fs::read_to_string(dir.join("personality.toml")).unwrap(),
        original_toml
    );
    assert_eq!(
        fs::read_to_string(dir.join("personas/clara/chat.md")).unwrap(),
        "Chat v1"
    );
    assert_eq!(
        fs::read_to_string(dir.join("personas/clara/cognitive.md")).unwrap(),
        "Cognitive v1"
    );
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);

    // A failed reload() after a good load must populate last_error() while keeping last-good.
    fs::write(dir.join("personality.toml"), "invalid = [toml").unwrap();
    assert!(matches!(mgr.reload(), Err(ConfigError::Parse(_))));
    assert_eq!(mgr.snapshot().revision_hash, snap1.revision_hash);
    assert!(mgr.last_error().is_some());

    // Restoring valid personality.toml and reloading clears last_error().
    fs::write(dir.join("personality.toml"), &original_toml).unwrap();
    let snap2 = mgr.reload().unwrap();
    assert_eq!(snap2.revision_hash, snap1.revision_hash);
    assert_eq!(mgr.last_error(), None);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn config_security_home_slashes_dot_paths_symlinks_and_persona_hash_delimiters() {
    // 1. Multi-slash ~//sub stays under $HOME rather than resetting to filesystem root.
    assert_eq!(
        expand_home_path_with_home("~//models/qwen", Some("/tmp/clara_test_home")).unwrap(),
        PathBuf::from("/tmp/clara_test_home/models/qwen")
    );
    assert!(expand_home_path_with_home("~/models", Some("   ")).is_err());
    assert!(expand_home_path_with_home("~/models", None).is_err());
    if let Ok(home) = std::env::var("HOME") {
        assert_eq!(
            expand_home_path("~//models/qwen").unwrap(),
            PathBuf::from(&home).join("models/qwen")
        );
    }

    // 2. Trailing /. and symlink escapes are rejected by safe_join_relative.
    let dir = temp_dir("cfg_sec_links");
    let outside = temp_dir("cfg_sec_outside");
    assert!(safe_join_relative(&dir, ".").is_err());
    assert!(safe_join_relative(&dir, "personas/.").is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, dir.join("escape_dir")).unwrap();
        assert!(matches!(
            safe_join_relative(&dir, "escape_dir/chat.md"),
            Err(ConfigError::PathSecurity(_))
        ));
    }

    // 3. PersonaStyle hash uses field delimiters so ("ab","c") != ("a","bc").
    let mut s1 = PersonaSnapshot {
        revision_hash: String::new(),
        schema_version: 1,
        name: "Clara".into(),
        biography: "Bio".into(),
        chat_prompt: "Chat".into(),
        cognitive_prompt: "Cog".into(),
        style: PersonaStyle {
            warmth: "ab".into(),
            humor: "c".into(),
            verbosity: "d".into(),
            period_flavor: "e".into(),
        },
        source_label: "test".into(),
    };
    let mut s2 = s1.clone();
    s2.style.warmth = "a".into();
    s2.style.humor = "bc".into();
    s1.revision_hash = compute_persona_hash(&s1);
    s2.revision_hash = compute_persona_hash(&s2);
    assert_ne!(s1.revision_hash, s2.revision_hash);

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&outside);
}
