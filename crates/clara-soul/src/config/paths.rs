use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::ConfigError;

pub(super) const MAX_PROMPT_BYTES: usize = 128 * 1024;
static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Resolves the library directory according to precedence:
/// `CLARA_LIBRARY_DIR` env -> `configured` -> `~/claraos/library`.
pub fn resolve_library_dir(configured: Option<&str>) -> Result<PathBuf, ConfigError> {
    if let Ok(env_val) = std::env::var("CLARA_LIBRARY_DIR") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return expand_home_path(trimmed);
        }
    }
    if let Some(cfg) = configured {
        let trimmed = cfg.trim();
        if !trimmed.is_empty() {
            return expand_home_path(trimmed);
        }
    }
    expand_home_path("~/claraos/library")
}

pub(super) fn expand_home_path_with_home(
    raw: &str,
    home: Option<&str>,
) -> Result<PathBuf, ConfigError> {
    if raw == "~" || raw.starts_with("~/") {
        let home = home
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .ok_or_else(|| {
                ConfigError::Validation("HOME is not set or empty for '~' path expansion".into())
            })?;
        let suffix = raw.strip_prefix("~/").unwrap_or("").trim_start_matches('/');
        if suffix.is_empty() {
            return Ok(PathBuf::from(home));
        }
        return Ok(PathBuf::from(home).join(suffix));
    }
    Ok(PathBuf::from(raw))
}

/// Expands leading `~` or `~/` using `HOME` without hard-coding any username.
pub fn expand_home_path(raw: &str) -> Result<PathBuf, ConfigError> {
    let home = std::env::var("HOME").ok();
    expand_home_path_with_home(raw, home.as_deref())
}

pub(super) fn read_bounded_utf8(path: &Path) -> Result<String, ConfigError> {
    let meta = fs::metadata(path)
        .map_err(|e| ConfigError::Io(format!("{}: {e}", path.display())))?;
    if meta.len() > MAX_PROMPT_BYTES as u64 {
        return Err(ConfigError::Validation(format!(
            "{} exceeds 128 KiB limit",
            path.display()
        )));
    }
    let text = fs::read_to_string(path)
        .map_err(|e| ConfigError::Io(format!("{}: {e}", path.display())))?;
    if text.len() > MAX_PROMPT_BYTES {
        return Err(ConfigError::Validation(format!(
            "{} exceeds 128 KiB limit",
            path.display()
        )));
    }
    if text.trim().is_empty() {
        return Err(ConfigError::Validation(format!(
            "{} cannot be empty",
            path.display()
        )));
    }
    Ok(text)
}

pub(super) fn validate_safe_relative_path(rel: &str) -> Result<&Path, ConfigError> {
    if rel.trim().is_empty() {
        return Err(ConfigError::PathSecurity(
            "personality path cannot be empty".into(),
        ));
    }
    if rel == "."
        || rel.ends_with("/.")
        || rel.ends_with("\\.")
        || rel.ends_with('/')
        || rel.ends_with('\\')
    {
        return Err(ConfigError::PathSecurity(format!(
            "personality path '{rel}' must name a file under config dir"
        )));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(ConfigError::PathSecurity(format!(
            "personality path '{rel}' must be relative to config dir"
        )));
    }
    let mut has_normal = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(ConfigError::PathSecurity(format!(
                    "personality path '{rel}' cannot escape config dir"
                )));
            }
        }
    }
    let valid_file_name = rel_path
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| !n.is_empty() && n != ".");
    if !has_normal || !valid_file_name {
        return Err(ConfigError::PathSecurity(format!(
            "personality path '{rel}' must name a file under config dir"
        )));
    }
    Ok(rel_path)
}

pub(super) fn safe_join_relative(root: &Path, rel: &str) -> Result<PathBuf, ConfigError> {
    let rel_path = validate_safe_relative_path(rel)?;
    let joined = root.join(rel_path);
    if let Ok(canon_root) = fs::canonicalize(root) {
        let mut probe = joined.as_path();
        loop {
            match fs::symlink_metadata(probe) {
                Ok(_) => {
                    let canon_probe = fs::canonicalize(probe).map_err(|e| {
                        ConfigError::PathSecurity(format!(
                            "personality path '{rel}' failed symlink resolution under config dir: {e}"
                        ))
                    })?;
                    if !canon_probe.starts_with(&canon_root) {
                        return Err(ConfigError::PathSecurity(format!(
                            "personality path '{rel}' escapes config dir via symlink"
                        )));
                    }
                    break;
                }
                Err(_) if probe != root => match probe.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => probe = parent,
                    _ => break,
                },
                Err(_) => break,
            }
        }
    }
    Ok(joined)
}

/// Atomically writes `data` to `target` via sibling temp file + `sync_all` + rename.
pub fn atomic_write_bytes(target: &Path, data: &[u8]) -> Result<(), ConfigError> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| ConfigError::Io(format!("{}: {e}", parent.display())))?;
    }
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(
        ".{}.tmp.{}.{}",
        target
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("clara"),
        std::process::id(),
        seq
    );
    let tmp_path = target.with_file_name(tmp_name);
    let write_res = (|| -> Result<(), ConfigError> {
        let mut f = fs::File::create(&tmp_path)
            .map_err(|e| ConfigError::Io(format!("{}: {e}", tmp_path.display())))?;
        f.write_all(data)
            .map_err(|e| ConfigError::Io(format!("{}: {e}", tmp_path.display())))?;
        f.sync_all()
            .map_err(|e| ConfigError::Io(format!("{}: {e}", tmp_path.display())))?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = fs::rename(&tmp_path, target) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io(format!("{}: {e}", target.display())));
    }
    Ok(())
}
