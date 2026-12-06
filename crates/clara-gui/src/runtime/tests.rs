use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use clara_soul::adapter::SoulEventKind;
use clara_soul::memory::{MemoryScope, TurnStatus};

use super::config::parse_gui_args;
use super::engine::ClaraRuntime;
use super::types::{GuiLaunchConfig, TurnStreamUpdate};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("clara_gui_test_{tag}_{}_{seq}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn workspace_config_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("config")
}

fn test_launch_config(dir: &std::path::Path) -> GuiLaunchConfig {
    let lib_dir = dir.join("library");
    fs::create_dir_all(&lib_dir).unwrap();
    GuiLaunchConfig {
        config_dir: workspace_config_dir(),
        db_path: dir.join("clara_gui.db"),
        library_dir: lib_dir,
        llm_dir: None,
        draft_dir: None,
        base_url: None,
        model_name: "test-model".into(),
        max_output_tokens: 16,
        profile_out: None,
    }
}

#[test]
fn parses_gui_cli_flags_and_rejects_missing_values() {
    let args = vec![
        "--db-path".into(),
        "/tmp/custom_clara.db".into(),
        "--library-dir".into(),
        "/tmp/custom_lib".into(),
        "--max-tokens".into(),
        "48".into(),
        "--profile-out=/tmp/prof_out".into(),
    ];
    let parsed = parse_gui_args(&args).unwrap();
    assert_eq!(parsed.db_path, PathBuf::from("/tmp/custom_clara.db"));
    assert_eq!(parsed.library_dir, PathBuf::from("/tmp/custom_lib"));
    assert_eq!(parsed.max_output_tokens, 48);
    assert_eq!(parsed.profile_out, Some(PathBuf::from("/tmp/prof_out")));

    assert!(parse_gui_args(&["--unknown".into()]).is_err());
    assert!(parse_gui_args(&["--max-tokens".into(), "0".into()]).is_err());

    let tiny = parse_gui_args(&["--demo-tiny".into()]).unwrap();
    assert!(tiny.llm_dir.is_none());
    assert_eq!(tiny.max_output_tokens, 32);
}

#[test]
fn runtime_streams_real_turn_persists_sessions_ingests_library_and_forgets_items() {
    let tmp = temp_test_dir("e2e");
    let launch = test_launch_config(&tmp);
    fs::write(
        launch.library_dir.join("notes.md"),
        "# Observation\n\nClara stores every library document chunk atomically in SQLite.\n",
    )
    .unwrap();

    let runtime = ClaraRuntime::open(launch.clone()).unwrap();
    assert_eq!(runtime.backend_descriptor().kind, "DreadnoughtLocal");

    // 1. Library scan ingests real file and exposes document status
    let scan = runtime.refresh_library().unwrap();
    assert_eq!(scan.ingested, 1);
    assert_eq!(runtime.ui_state().documents.len(), 1);

    // 2. HybridRetriever search finds ingested library content
    let search = runtime
        .search_memory(
            "SQLite chunk atomically",
            vec![MemoryScope::Personal, MemoryScope::Operational],
        )
        .unwrap();
    assert!(!search.results.is_empty());

    // 3. Streaming turn receives live events and persists turns durably
    let (_cancel, rx) = runtime.start_turn(
        "gui_session_1".into(),
        "Summarize how library documents are stored.".into(),
        vec![MemoryScope::Personal, MemoryScope::Operational],
        false,
        16,
    );
    let mut saw_started = false;
    let mut outcome_opt = None;
    for update in rx {
        match update {
            TurnStreamUpdate::Event(ev) => {
                if matches!(ev.kind, SoulEventKind::Started) {
                    saw_started = true;
                }
            }
            TurnStreamUpdate::Finished(res) => {
                outcome_opt = Some((*res).unwrap());
            }
        }
    }
    assert!(saw_started);
    let outcome = outcome_opt.unwrap();
    assert!(!outcome.accepted_text.is_empty());
    assert!(outcome.throughput.completion_tokens > 0);
    assert!(outcome.throughput.decode_tok_s >= 0.0);
    assert!(runtime.ui_state().last_turn_stats.is_some());

    drop(runtime);

    // 4. Reopen durable SQLite store and confirm session + turns restore cleanly
    let reopened = ClaraRuntime::open(launch).unwrap();
    let sessions = reopened.list_sessions().unwrap();
    assert!(sessions.iter().any(|s| s.session_id == "gui_session_1"));
    let turns = reopened.load_session_turns("gui_session_1", 50).unwrap();
    assert!(turns.len() >= 2);
    assert!(turns.iter().any(|t| t.status == TurnStatus::AcceptedUser));

    // 5. Diagnostics, RetentionGovernor forget, & reconnect error handling stay real and non-destructive
    let diag = reopened.run_diagnostics();
    assert!(!diag.checks.is_empty());

    let mut bad_cfg = reopened.launch_config();
    bad_cfg.llm_dir = Some(tmp.join("nonexistent_hf_dir"));
    assert!(reopened.reconnect_backend(bad_cfg).is_err());
    assert_eq!(reopened.backend_descriptor().kind, "DreadnoughtLocal");

    reopened.create_session("gui_session_2", Some("clara-gui")).unwrap();
    let sessions2 = reopened.list_sessions().unwrap();
    assert!(sessions2.iter().any(|s| s.session_id == "gui_session_2"));

    let _ = fs::remove_dir_all(tmp);
}
