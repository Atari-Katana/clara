//! Pure-Rust resumable, SHA-256-verified Hugging Face model downloader built on
//! `reqwest` + `tokio` + `sha2` (zero Python or `huggingface_hub` dependencies).

mod http;
mod transfer;

use std::path::{Component, Path, PathBuf};

pub use http::list_hf_repo_files;
pub use transfer::{download_hf_repo, download_hf_repo_blocking};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfFileSpec {
    pub rfilename: String,
    pub size: Option<u64>,
    pub lfs_sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct DownloadOptions {
    pub hub_base_url: String,
    pub hf_token: Option<String>,
    pub include_all_files: bool,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        let token = std::env::var("HF_TOKEN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        Self {
            hub_base_url: "https://huggingface.co".to_string(),
            hf_token: token,
            include_all_files: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoDownloadReport {
    pub repo_id: String,
    pub local_dir: PathBuf,
    pub files_downloaded: usize,
    pub files_skipped: usize,
    pub total_bytes: u64,
}

/// Extracts the local directory leaf name from a Hugging Face repo ID
/// (e.g. `"Qwen/Qwen3-4B-Instruct-2507"` -> `"Qwen3-4B-Instruct-2507"`).
pub fn repo_dir_name(repo_id: &str) -> &str {
    repo_id
        .trim()
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(repo_id)
}

pub fn validate_safe_rel_path(rfilename: &str) -> Result<PathBuf, String> {
    if rfilename.is_empty()
        || rfilename.starts_with('/')
        || rfilename.ends_with('/')
        || rfilename.contains('\\')
        || rfilename.contains('\0')
    {
        return Err(format!("unsafe repository path '{rfilename}'"));
    }
    let p = Path::new(rfilename);
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_string_lossy();
                if s.is_empty() || s.starts_with('.') {
                    return Err(format!(
                        "disallowed hidden/relative component in '{rfilename}'"
                    ));
                }
            }
            _ => return Err(format!("unsafe path component in '{rfilename}'")),
        }
    }
    Ok(p.to_path_buf())
}

pub fn should_download_file(rfilename: &str, include_all: bool) -> bool {
    if validate_safe_rel_path(rfilename).is_err() {
        return false;
    }
    if include_all {
        return true;
    }
    let file_name = Path::new(rfilename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rfilename);
    if file_name.ends_with(".safetensors") {
        return true;
    }
    matches!(
        file_name,
        "config.json"
            | "generation_config.json"
            | "model.safetensors.index.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "vocab.json"
            | "merges.txt"
            | "LICENSE"
    )
}

#[cfg(test)]
mod tests;
