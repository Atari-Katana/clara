use std::path::{Path, PathBuf};
use std::sync::Arc;

use clara_soul::adapter::{
    DreadnoughtInferenceBackend, InferenceBackend, OpenAiCompatibleConfig,
    OpenAiCompatibleSseBackend,
};
use clara_soul::config::{expand_home_path, resolve_library_dir, SoulConfig};
use dreadnought_rotorquant::Mode as RotorQuantMode;

use super::types::{BackendDescriptor, GuiLaunchConfig};

/// Loads `clara-soul.toml` inside `cfg_dir` when present, falling back to validated defaults.
pub fn load_soul_config(cfg_dir: &Path) -> SoulConfig {
    let toml_path = cfg_dir.join("clara-soul.toml");
    if toml_path.exists() {
        SoulConfig::load_from_path(&toml_path).unwrap_or_default()
    } else {
        SoulConfig::default()
    }
}

/// Parses `CLARA_ROTORQUANT_MODE` / config string into the typed `RotorQuantMode`.
pub fn parse_rotor_mode(s: &str) -> RotorQuantMode {
    match s.trim() {
        "rq3_planar" => RotorQuantMode::Rq3Planar,
        "rq4_planar" => RotorQuantMode::Rq4Planar,
        "rq4_iso" => RotorQuantMode::Rq4Iso,
        _ => RotorQuantMode::Rq3Iso,
    }
}

/// Computes the default durable SQLite path for the desktop UI (`$XDG_DATA_HOME` or `~/.local/share`).
pub fn default_gui_db_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("clara").join("clara_soul.db");
        }
    }
    expand_home_path("~/.local/share/clara/clara_soul.db")
        .unwrap_or_else(|_| PathBuf::from(".clara/clara_soul.db"))
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn resolve_path_arg(raw: &str, flag: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(format!("{flag} requires a non-empty path"));
    }
    expand_home_path(trimmed).map_err(|e| format!("{flag}: {e}"))
}

fn opt_env_path(name: &str, cfg_default: Option<&str>) -> Option<PathBuf> {
    non_empty_env(name)
        .or_else(|| cfg_default.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string))
        .and_then(|raw| expand_home_path(&raw).ok())
}

/// Parses desktop CLI flags and environment overrides cleanly.
pub fn parse_gui_args(args: &[String]) -> Result<GuiLaunchConfig, String> {
    let mut config_dir = PathBuf::from("config");
    let mut db_path: Option<PathBuf> = None;
    let mut library_dir: Option<PathBuf> = None;
    let mut llm_dir: Option<PathBuf> = None;
    let mut draft_dir: Option<PathBuf> = None;
    let mut base_url: Option<String> = None;
    let mut model_name: Option<String> = None;
    let mut max_output_tokens: Option<usize> = None;
    let mut profile_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        if let Some(raw_prof) = flag.strip_prefix("--profile-out=") {
            profile_out = Some(resolve_path_arg(raw_prof, "--profile-out")?);
            i += 1;
            continue;
        }
        match flag {
            "--config-dir" => {
                let v = args.get(i + 1).ok_or("--config-dir requires a path")?;
                config_dir = resolve_path_arg(v, "--config-dir")?;
                i += 2;
            }
            "--db-path" => {
                let v = args.get(i + 1).ok_or("--db-path requires a file path")?;
                db_path = Some(resolve_path_arg(v, "--db-path")?);
                i += 2;
            }
            "--library-dir" => {
                let v = args.get(i + 1).ok_or("--library-dir requires a path")?;
                library_dir = Some(resolve_path_arg(v, "--library-dir")?);
                i += 2;
            }
            "--llm-dir" | "--hf-model-dir" => {
                let v = args.get(i + 1).ok_or_else(|| format!("{flag} requires a path"))?;
                llm_dir = Some(resolve_path_arg(v, flag)?);
                i += 2;
            }
            "--draft-dir" | "--draft-model-dir" => {
                let v = args.get(i + 1).ok_or_else(|| format!("{flag} requires a path"))?;
                draft_dir = Some(resolve_path_arg(v, flag)?);
                i += 2;
            }
            "--base-url" => {
                let v = args.get(i + 1).ok_or("--base-url requires a URL")?;
                let t = v.trim();
                if t.is_empty() {
                    return Err("--base-url cannot be empty".into());
                }
                base_url = Some(t.to_string());
                i += 2;
            }
            "--model" => {
                let v = args.get(i + 1).ok_or("--model requires a model name")?;
                let t = v.trim();
                if t.is_empty() {
                    return Err("--model cannot be empty".into());
                }
                model_name = Some(t.to_string());
                i += 2;
            }
            "--max-tokens" => {
                let v = args.get(i + 1).ok_or("--max-tokens requires an integer")?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-tokens '{v}'"))?;
                if parsed == 0 {
                    return Err("--max-tokens must be >= 1".into());
                }
                max_output_tokens = Some(parsed);
                i += 2;
            }
            "--profile-out" => {
                let v = args.get(i + 1).ok_or("--profile-out requires a directory")?;
                profile_out = Some(resolve_path_arg(v, "--profile-out")?);
                i += 2;
            }
            other => return Err(format!("Unknown GUI flag: {other}")),
        }
    }

    let cfg = load_soul_config(&config_dir);
    let resolved_lib = match library_dir {
        Some(p) => p,
        None => resolve_library_dir(cfg.library_dir.as_deref())
            .map_err(|e| format!("failed to resolve library_dir: {e}"))?,
    };
    let resolved_llm = llm_dir.or_else(|| opt_env_path("CLARA_LLM_DIR", cfg.inference.model_dir.as_deref()));
    let resolved_draft = draft_dir.or_else(|| {
        opt_env_path(
            "CLARA_DRAFT_MODEL_DIR",
            cfg.inference.draft_model_dir.as_deref(),
        )
    });
    let resolved_base_url = base_url.or_else(|| non_empty_env("CLARA_BASE_URL"));
    let resolved_model = model_name
        .or_else(|| non_empty_env("CLARA_MODEL"))
        .unwrap_or_else(|| cfg.inference.model_repo.clone());
    let default_tokens = if resolved_base_url.is_some() || resolved_llm.is_some() {
        128
    } else {
        32
    };

    Ok(GuiLaunchConfig {
        config_dir,
        db_path: db_path.unwrap_or_else(default_gui_db_path),
        library_dir: resolved_lib,
        llm_dir: resolved_llm,
        draft_dir: resolved_draft,
        base_url: resolved_base_url,
        model_name: resolved_model,
        max_output_tokens: max_output_tokens.unwrap_or(default_tokens),
        profile_out,
    })
}

/// Builds the active `InferenceBackend` and honest descriptor from launch configuration.
pub fn build_backend(
    launch: &GuiLaunchConfig,
    cfg: &SoulConfig,
) -> Result<(Arc<dyn InferenceBackend>, BackendDescriptor), String> {
    if let Some(ref url) = launch.base_url {
        let backend = OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
            base_url: url.clone(),
            model: launch.model_name.clone(),
            ..Default::default()
        })
        .map_err(|e| format!("OpenAiCompatibleSseBackend failed: {e}"))?;
        let desc = BackendDescriptor {
            kind: "OpenAiCompatibleSse".into(),
            detail: format!("{} @ {}", launch.model_name, url),
            context_window: backend.context_window(),
        };
        return Ok((Arc::new(backend), desc));
    }

    let rotor_mode = parse_rotor_mode(&cfg.inference.rotorquant_mode);
    if let Some(ref dir) = launch.llm_dir {
        let backend = DreadnoughtInferenceBackend::from_hf_dirs(
            dir,
            launch.draft_dir.as_deref(),
            rotor_mode,
            777,
        )
        .map_err(|e| format!("Dreadnought HF load failed ({}): {e}", dir.display()))?;
        let draft_note = launch
            .draft_dir
            .as_ref()
            .map(|d| format!(" + EAGLE-3 ({})", d.display()))
            .unwrap_or_default();
        let desc = BackendDescriptor {
            kind: "DreadnoughtHF".into(),
            detail: format!("{}{}", dir.display(), draft_note),
            context_window: backend.context_window(),
        };
        return Ok((Arc::new(backend), desc));
    }

    let backend = DreadnoughtInferenceBackend::new(rotor_mode, 42, 777);
    let desc = BackendDescriptor {
        kind: "DreadnoughtLocal".into(),
        detail: format!("Deterministic tiny Dreadnought ({})", rotor_mode.name()),
        context_window: backend.context_window(),
    };
    Ok((Arc::new(backend), desc))
}
