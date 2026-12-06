use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use crate::config::SoulConfig;

use super::checks::{
    resolve_diag_model_dir, run_html_odt_diagnostic_check, validate_local_llm_weights,
};
use super::{run_diagnostics_with_llm, CheckStatus, DIAG_TEMP_COUNTER};

#[test]
fn invalid_toml_config_fails_config_and_inference_checks() {
    let dir = std::env::temp_dir().join(format!(
        "clara_diag_bad_toml_{}_{}",
        std::process::id(),
        DIAG_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("clara-soul.toml"), "[soul]\ninference = \"broken").unwrap();

    let report = run_diagnostics_with_llm(&dir, None, None, None);
    let cfg_chk = report
        .checks
        .iter()
        .find(|c| c.name == "config_and_library_dir")
        .unwrap();
    let inf_chk = report
        .checks
        .iter()
        .find(|c| c.name == "default_inference_models")
        .unwrap();
    assert_eq!(cfg_chk.status, CheckStatus::Fail);
    assert_eq!(inf_chk.status, CheckStatus::Fail);
    assert!(inf_chk.detail.contains("config_error="));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn empty_whitespace_model_dir_is_rejected_without_bogus_path_lookup() {
    let dir = std::env::temp_dir().join(format!(
        "clara_diag_empty_dir_{}_{}",
        std::process::id(),
        DIAG_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("clara-soul.toml"),
        "[soul.inference]\nmodel_dir = \"   \"\n",
    )
    .unwrap();

    let report = run_diagnostics_with_llm(&dir, None, None, None);
    let inf_chk = report
        .checks
        .iter()
        .find(|c| c.name == "default_inference_models")
        .unwrap();
    assert_eq!(inf_chk.status, CheckStatus::Fail);
    assert!(!inf_chk.detail.contains("local_llm=invalid"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resolves_tilde_and_trimmed_model_dirs_consistently() {
    let trimmed = resolve_diag_model_dir(
        None,
        "CLARA_DIAG_TEST_UNSET_MODEL_DIR",
        Some("  /tmp/clara_trimmed_model  "),
    )
    .unwrap();
    assert_eq!(trimmed, Some(PathBuf::from("/tmp/clara_trimmed_model")));

    let explicit = Path::new("/tmp/clara_explicit_model");
    let chosen = resolve_diag_model_dir(
        Some(explicit),
        "CLARA_DIAG_TEST_UNSET_MODEL_DIR",
        Some("  /tmp/clara_cfg_model  "),
    )
    .unwrap();
    assert_eq!(chosen, Some(explicit.to_path_buf()));

    let tilde_res = resolve_diag_model_dir(
        None,
        "CLARA_DIAG_TEST_UNSET_MODEL_DIR",
        Some("  ~/clara_nonexistent_diag_model  "),
    );
    if let Ok(home) = std::env::var("HOME") {
        assert_eq!(
            tilde_res.unwrap(),
            Some(PathBuf::from(&home).join("clara_nonexistent_diag_model"))
        );

        // End-to-end check: run_diagnostics_with_llm expands ~/ in config instead of looking up literal "~/...".
        let dir = std::env::temp_dir().join(format!(
            "clara_diag_tilde_cfg_{}_{}",
            std::process::id(),
            DIAG_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut cfg = SoulConfig::default();
        cfg.inference.model_dir = Some("  ~/clara_nonexistent_diag_model  ".into());
        cfg.save_atomic(&dir.join("clara-soul.toml")).unwrap();

        let report = run_diagnostics_with_llm(&dir, None, None, None);
        let inf_chk = report
            .checks
            .iter()
            .find(|c| c.name == "default_inference_models")
            .unwrap();
        assert_eq!(inf_chk.status, CheckStatus::Fail);
        assert!(
            inf_chk.detail.contains("local_llm=invalid("),
            "expected local_llm=invalid in detail: {}",
            inf_chk.detail
        );
        assert!(!inf_chk.detail.contains("config_error="));
        assert!(!inf_chk.detail.contains("~/clara_nonexistent_diag_model"));

        let _ = fs::remove_dir_all(&dir);
    } else {
        assert!(tilde_res.is_err());
    }
}

#[test]
fn concurrent_html_odt_diagnostic_checks_do_not_collide() {
    let handles: Vec<_> = (0..4)
        .map(|_| std::thread::spawn(run_html_odt_diagnostic_check))
        .collect();
    for h in handles {
        let chk = h.join().unwrap();
        assert_eq!(
            chk.status,
            CheckStatus::Pass,
            "concurrent html/odt diagnostic failed: {}",
            chk.detail
        );
    }
}

#[test]
fn local_llm_diagnostics_validates_sharded_index_and_rejects_missing_empty_or_traversal_shards() {
    let dir = std::env::temp_dir().join(format!(
        "clara_diag_shards_{}_{}",
        std::process::id(),
        DIAG_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    assert!(validate_local_llm_weights(&dir).is_err());

    fs::write(dir.join("model.safetensors"), b"").unwrap();
    assert!(validate_local_llm_weights(&dir).is_err());
    let _ = fs::remove_file(dir.join("model.safetensors"));

    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"w":"../escape.safetensors"}}"#,
    )
    .unwrap();
    assert!(validate_local_llm_weights(&dir).is_err());

    fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"w":"model-00001.safetensors"}}"#,
    )
    .unwrap();
    assert!(validate_local_llm_weights(&dir).is_err());

    fs::write(dir.join("model-00001.safetensors"), b"").unwrap();
    assert!(validate_local_llm_weights(&dir).is_err());

    fs::write(dir.join("model-00001.safetensors"), b"weights").unwrap();
    assert!(validate_local_llm_weights(&dir).is_ok());

    let _ = fs::remove_dir_all(&dir);
}
