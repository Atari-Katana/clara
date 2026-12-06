use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use clara_soul::config::SoulConfig;
use dreadnought_rotorquant::Mode as RotorQuantMode;

use super::args::{
    parse_bench_samples, parse_chat_args, parse_diagnostics_args, resolve_optional_dir_override,
    validate_download_dirs,
};
use super::profile::{
    extract_profile_out_flag, finish_cli_profile_session, start_cli_profile_session,
};
use super::{load_cli_config, parse_rotor_mode};

static CLI_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_cli_dir(tag: &str) -> PathBuf {
    let seq = CLI_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "clara_soul_cli_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn parse_rotor_mode_maps_all_variants_and_defaults() {
    assert_eq!(parse_rotor_mode("rq3_planar"), RotorQuantMode::Rq3Planar);
    assert_eq!(parse_rotor_mode("rq4_planar"), RotorQuantMode::Rq4Planar);
    assert_eq!(parse_rotor_mode("rq4_iso"), RotorQuantMode::Rq4Iso);
    assert_eq!(parse_rotor_mode("rq3_iso"), RotorQuantMode::Rq3Iso);
    assert_eq!(parse_rotor_mode("unknown"), RotorQuantMode::Rq3Iso);
}

#[test]
fn load_cli_config_reads_valid_toml_and_falls_back_on_missing_or_invalid() {
    let dir = temp_cli_dir("load_cfg");
    assert_eq!(load_cli_config(&dir), SoulConfig::default());

    let mut custom = SoulConfig::default();
    custom.inference.rotorquant_mode = "rq4_planar".to_string();
    custom.library.workers = 3;
    custom.save_atomic(&dir.join("clara-soul.toml")).unwrap();

    let loaded = load_cli_config(&dir);
    assert_eq!(loaded.inference.rotorquant_mode, "rq4_planar");
    assert_eq!(loaded.library.workers, 3);

    fs::write(dir.join("clara-soul.toml"), "not = [valid").unwrap();
    assert_eq!(load_cli_config(&dir), SoulConfig::default());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parse_diagnostics_args_validates_flags_and_expands_tilde() {
    let home = std::env::var("HOME").unwrap();
    let (m, l, d) = parse_diagnostics_args(&[
        "--model-dir".into(),
        "~/embed".into(),
        "--hf-model-dir".into(),
        "~/llm".into(),
        "--draft-model-dir".into(),
        "/opt/draft".into(),
    ])
    .unwrap();
    assert_eq!(m, Some(PathBuf::from(&home).join("embed")));
    assert_eq!(l, Some(PathBuf::from(&home).join("llm")));
    assert_eq!(d, Some(PathBuf::from("/opt/draft")));

    assert!(parse_diagnostics_args(&["--model-dir".into()]).is_err());
    assert!(parse_diagnostics_args(&["--llm-dir".into(), "   ".into()]).is_err());
    assert!(parse_diagnostics_args(&["--bogus-flag".into()]).is_err());
}

#[test]
fn resolve_optional_dir_override_respects_precedence_filters_empty_and_expands_tilde() {
    let home = std::env::var("HOME").unwrap();
    let env_name = "CLARA_TEST_CLI_OVERRIDE_DIR";
    unsafe { std::env::remove_var(env_name) };

    assert_eq!(
        resolve_optional_dir_override(None, env_name, Some("   ")).unwrap(),
        None
    );
    assert_eq!(
        resolve_optional_dir_override(None, env_name, Some("~/cfg_model")).unwrap(),
        Some(PathBuf::from(&home).join("cfg_model"))
    );

    unsafe { std::env::set_var(env_name, "~/env_model") };
    assert_eq!(
        resolve_optional_dir_override(None, env_name, Some("~/cfg_model")).unwrap(),
        Some(PathBuf::from(&home).join("env_model"))
    );
    assert_eq!(
        resolve_optional_dir_override(
            Some(PathBuf::from("/cli/model")),
            env_name,
            Some("~/cfg_model")
        )
        .unwrap(),
        Some(PathBuf::from("/cli/model"))
    );

    unsafe { std::env::remove_var(env_name) };
}

#[test]
fn cli_parsers_handle_double_dash_unknown_flags_bench_samples_and_download_collision() {
    // chat accepts `--` and forwards subsequent `--stream` literally as prompt text.
    let parsed = parse_chat_args(
        &[
            "--stream".into(),
            "--max-tokens".into(),
            "32".into(),
            "--".into(),
            "--stream".into(),
            "hello".into(),
        ],
        "default-model",
    )
    .unwrap();
    assert!(parsed.stream);
    assert_eq!(parsed.max_tokens, Some(32));
    assert_eq!(parsed.message, "--stream hello");

    // Unknown flags or zero max-tokens are rejected.
    assert!(parse_chat_args(&["--unknown-flag".into()], "m").is_err());
    assert!(parse_chat_args(&["--max-tokens".into(), "0".into()], "m").is_err());

    // bench/throughput sample parser rejects 0, non-integers, and trailing args.
    assert_eq!(parse_bench_samples(&[], 15).unwrap(), 15);
    assert_eq!(parse_bench_samples(&["8".into()], 15).unwrap(), 8);
    assert!(parse_bench_samples(&["0".into()], 15).is_err());
    assert!(parse_bench_samples(&["abc".into()], 15).is_err());
    assert!(parse_bench_samples(&["5".into(), "extra".into()], 15).is_err());

    // download rejects colliding llm_dir == draft_dir unless --skip-draft is set.
    let shared = PathBuf::from("/tmp/models/same");
    assert!(validate_download_dirs(&shared, &shared, false).is_err());
    assert!(validate_download_dirs(&shared, &shared, true).is_ok());
}

#[test]
fn profile_out_flag_parses_before_after_and_respects_double_dash() {
    let args1 = vec![
        "--profile-out".into(),
        "/tmp/prof1".into(),
        "bench".into(),
        "5".into(),
    ];
    let (dir1, rem1) = extract_profile_out_flag(&args1).unwrap();
    assert_eq!(dir1, Some(PathBuf::from("/tmp/prof1")));
    assert_eq!(rem1, vec!["bench", "5"]);

    let args2 = vec![
        "chat".into(),
        "--profile-out=/tmp/prof2".into(),
        "--".into(),
        "--profile-out".into(),
        "literal".into(),
    ];
    let (dir2, rem2) = extract_profile_out_flag(&args2).unwrap();
    assert_eq!(dir2, Some(PathBuf::from("/tmp/prof2")));
    assert_eq!(rem2, vec!["chat", "--", "--profile-out", "literal"]);

    let args_none = vec!["diagnostics".into()];
    let (dir3, rem3) = extract_profile_out_flag(&args_none).unwrap();
    assert!(dir3.is_none());
    assert_eq!(rem3, vec!["diagnostics"]);

    assert!(extract_profile_out_flag(&["--profile-out".into()]).is_err());
    assert!(extract_profile_out_flag(&["--profile-out=".into()]).is_err());
}

#[test]
fn cli_profile_session_writes_artifacts_and_preserves_formats_contract() {
    let out_dir = temp_cli_dir("artifacts");
    let mut session = start_cli_profile_session(Some(out_dir.clone()), "formats_smoke");
    assert!(session.is_some());

    // Simulate a command emitting structured JSON while an active coordinator/formats span runs.
    let _span = tracing::info_span!(target: "clara_soul::cli", "cli.formats_smoke").entered();
    let matrix = clara_soul::library::format_capability_matrix();
    drop(_span);

    finish_cli_profile_session(&mut session);

    let trace_json = fs::read_to_string(out_dir.join("trace.json")).unwrap();
    let summary_json = fs::read_to_string(out_dir.join("summary.json")).unwrap();
    let trace_val: serde_json::Value = serde_json::from_str(&trace_json).unwrap();
    let summary_val: serde_json::Value = serde_json::from_str(&summary_json).unwrap();
    assert!(trace_val.get("traceEvents").and_then(|v| v.as_array()).is_some());
    assert!(summary_val["captured_spans"].as_u64().unwrap() >= 1);
    assert!(!matrix.is_empty());

    let _ = fs::remove_dir_all(out_dir);
}

