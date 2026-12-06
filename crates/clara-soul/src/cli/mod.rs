mod args;
mod commands;
mod profile;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clara_soul::adapter::{DreadnoughtInferenceBackend, InferenceBackend, SharedInferenceScheduler};
use clara_soul::config::{InlinePersonaConfig, PersonaManager, SoulConfig};
use clara_soul::coordinator::SoulCoordinator;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

pub(super) fn build_cli_coordinator(
    cfg_dir: PathBuf,
    cfg: SoulConfig,
    backend: Arc<dyn InferenceBackend>,
) -> SoulCoordinator {
    let store = SoulStore::open_in_memory().unwrap();
    let mut persona =
        PersonaManager::load(cfg_dir, &cfg.personality_file, cfg.inline_persona.clone());
    let snap = persona.snapshot();
    let prompt_tokens = backend
        .count_tokens(&snap.chat_prompt)
        .unwrap_or_else(|| snap.chat_prompt.chars().count().div_ceil(4));
    if prompt_tokens > backend.context_window() / 2 {
        persona = PersonaManager::load(
            PathBuf::from(".dreadnought-compact-persona"),
            &cfg.personality_file,
            Some(InlinePersonaConfig {
                name: Some(snap.name),
                biography: Some(snap.biography),
                chat_prompt: Some("You are Clara Pennington.".into()),
                cognitive_prompt: Some(snap.cognitive_prompt),
            }),
        );
    }
    let embedder = Arc::new(LexicalOnlyProvider::new(
        "CLI run without provisioned ONNX or HTTP embedding endpoint",
        "chk1",
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    SoulCoordinator::new(cfg, store, persona, embedder, None, sched)
}

pub(super) fn default_dreadnought_backend(rotor_mode: RotorQuantMode) -> Arc<dyn InferenceBackend> {
    Arc::new(DreadnoughtInferenceBackend::new(rotor_mode, 42, 777))
}

pub(super) fn load_cli_config(cfg_dir: &Path) -> SoulConfig {
    let toml_path = cfg_dir.join("clara-soul.toml");
    if toml_path.exists() {
        SoulConfig::load_from_path(&toml_path).unwrap_or_else(|e| {
            eprintln!("Warning: failed to load {}: {e}; using defaults", toml_path.display());
            SoulConfig::default()
        })
    } else {
        SoulConfig::default()
    }
}

pub(super) fn parse_rotor_mode(s: &str) -> RotorQuantMode {
    match s {
        "rq3_planar" => RotorQuantMode::Rq3Planar,
        "rq4_planar" => RotorQuantMode::Rq4Planar,
        "rq4_iso" => RotorQuantMode::Rq4Iso,
        _ => RotorQuantMode::Rq3Iso,
    }
}

pub(super) fn run() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let (profile_out, args) = match profile::extract_profile_out_flag(&raw_args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("diagnostics");
    let sub_args = args.get(1..).unwrap_or(&[]);
    let cfg_dir = PathBuf::from("config");

    let mut profile_session = profile::start_cli_profile_session(profile_out, cmd);
    let exit_code = match cmd {
        "diagnostics" => commands::cmd_diagnostics(&cfg_dir, sub_args),
        "bench" => commands::cmd_bench(sub_args),
        "throughput" => commands::cmd_throughput(sub_args),
        "formats" => commands::cmd_formats(sub_args),
        "chat" => commands::cmd_chat(cfg_dir, sub_args),
        "daemon" => commands::cmd_daemon(cfg_dir, sub_args),
        "download" => commands::cmd_download(&cfg_dir, sub_args),
        "profile-tools" => profile::cmd_profile_tools(sub_args),
        "profile-compare" => profile::cmd_profile_compare(sub_args),
        other => {
            eprintln!(
                "Usage: clara-soul [--profile-out <dir>] [diagnostics|bench [samples]|throughput [samples]|formats|chat|daemon|download|profile-tools|profile-compare] (unknown: {other})"
            );
            2
        }
    };
    profile::finish_cli_profile_session(&mut profile_session);
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
}
