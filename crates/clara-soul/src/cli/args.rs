use std::path::{Path, PathBuf};

use clara_soul::config::expand_home_path;

pub(super) type DiagDirArgs = (Option<PathBuf>, Option<PathBuf>, Option<PathBuf>);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ChatCliArgs {
    pub(super) stream: bool,
    pub(super) custom_lib_dir: Option<PathBuf>,
    pub(super) base_url: Option<String>,
    pub(super) model_name: String,
    pub(super) llm_dir: Option<PathBuf>,
    pub(super) draft_dir: Option<PathBuf>,
    pub(super) max_tokens: Option<usize>,
    pub(super) message: String,
}

pub(super) fn resolve_cli_path(raw: &str) -> Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path cannot be empty".to_string());
    }
    expand_home_path(trimmed).map_err(|e| e.to_string())
}

pub(super) fn resolve_optional_dir_override(
    cli_val: Option<PathBuf>,
    env_var: &str,
    cfg_val: Option<&str>,
) -> Result<Option<PathBuf>, String> {
    if let Some(p) = cli_val {
        return Ok(Some(p));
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

pub(super) fn parse_diagnostics_args(flag_args: &[String]) -> Result<DiagDirArgs, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut llm_dir: Option<PathBuf> = None;
    let mut draft_dir: Option<PathBuf> = None;
    let mut i = 0;
    while i < flag_args.len() {
        match flag_args[i].as_str() {
            "--model-dir" => {
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| "--model-dir requires a path".to_string())?;
                model_dir = Some(resolve_cli_path(p)?);
                i += 2;
            }
            "--llm-dir" | "--hf-model-dir" => {
                let flag = flag_args[i].as_str();
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} requires a directory path"))?;
                llm_dir = Some(resolve_cli_path(p)?);
                i += 2;
            }
            "--draft-dir" | "--draft-model-dir" => {
                let flag = flag_args[i].as_str();
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| format!("{flag} requires a directory path"))?;
                draft_dir = Some(resolve_cli_path(p)?);
                i += 2;
            }
            other => {
                return Err(format!("Unknown diagnostics flag: {other}"));
            }
        }
    }
    Ok((model_dir, llm_dir, draft_dir))
}

pub(super) fn parse_bench_samples(
    extra_args: &[String],
    default_samples: usize,
) -> Result<usize, String> {
    match extra_args {
        [] => Ok(default_samples),
        [raw] => {
            let n = raw
                .parse::<usize>()
                .map_err(|_| format!("invalid sample count '{raw}'; expected positive integer"))?;
            if n == 0 {
                return Err("sample count must be >= 1".to_string());
            }
            Ok(n)
        }
        _ => Err(format!(
            "unexpected extra arguments: {}",
            extra_args[1..].join(" ")
        )),
    }
}

pub(super) fn parse_chat_args(
    flag_args: &[String],
    default_model: &str,
) -> Result<ChatCliArgs, String> {
    let mut stream = false;
    let mut custom_lib_dir: Option<PathBuf> = None;
    let mut base_url: Option<String> = None;
    let mut model_name = default_model.to_string();
    let mut llm_dir: Option<PathBuf> = None;
    let mut draft_dir: Option<PathBuf> = None;
    let mut max_tokens: Option<usize> = None;
    let mut msg_parts: Vec<String> = Vec::new();
    let mut after_double_dash = false;
    let mut i = 0;

    while i < flag_args.len() {
        let arg = flag_args[i].as_str();
        if after_double_dash {
            msg_parts.push(arg.to_string());
            i += 1;
            continue;
        }
        match arg {
            "--" => {
                after_double_dash = true;
                i += 1;
            }
            "--stream" => {
                stream = true;
                i += 1;
            }
            "--library-dir" => {
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| "--library-dir requires a path".to_string())?;
                custom_lib_dir = Some(
                    resolve_cli_path(p).map_err(|e| format!("Invalid --library-dir: {e}"))?,
                );
                i += 2;
            }
            "--base-url" => {
                let u = flag_args
                    .get(i + 1)
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "--base-url requires a non-empty URL".to_string())?;
                base_url = Some(u.to_string());
                i += 2;
            }
            "--model" => {
                let m = flag_args
                    .get(i + 1)
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "--model requires a non-empty model name".to_string())?;
                model_name = m.to_string();
                i += 2;
            }
            "--llm-dir" | "--hf-model-dir" => {
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| "--llm-dir requires a directory path".to_string())?;
                llm_dir =
                    Some(resolve_cli_path(p).map_err(|e| format!("Invalid --llm-dir: {e}"))?);
                i += 2;
            }
            "--draft-dir" | "--draft-model-dir" => {
                let p = flag_args
                    .get(i + 1)
                    .ok_or_else(|| "--draft-dir requires a directory path".to_string())?;
                draft_dir =
                    Some(resolve_cli_path(p).map_err(|e| format!("Invalid --draft-dir: {e}"))?);
                i += 2;
            }
            "--max-tokens" => {
                let raw = flag_args
                    .get(i + 1)
                    .ok_or_else(|| "--max-tokens requires a positive integer".to_string())?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| "--max-tokens requires a positive integer".to_string())?;
                if n == 0 {
                    return Err("--max-tokens requires a positive integer >= 1".to_string());
                }
                max_tokens = Some(n);
                i += 2;
            }
            other if other.starts_with('-') && other != "-" => {
                return Err(format!("Unknown chat flag: {other}"));
            }
            other => {
                msg_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    let message = if msg_parts.is_empty() {
        "Good evening, Clara. What is our current Dreadnought status?".to_string()
    } else {
        msg_parts.join(" ")
    };

    Ok(ChatCliArgs {
        stream,
        custom_lib_dir,
        base_url,
        model_name,
        llm_dir,
        draft_dir,
        max_tokens,
        message,
    })
}

pub(super) fn validate_download_dirs(
    llm_dir: &Path,
    draft_dir: &Path,
    skip_draft: bool,
) -> Result<(), String> {
    if !skip_draft && llm_dir == draft_dir {
        return Err(format!(
            "target and draft model resolve to the same local directory '{}'",
            llm_dir.display()
        ));
    }
    Ok(())
}
