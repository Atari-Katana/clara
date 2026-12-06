use std::path::{Component, Path};
use std::time::Duration;

use reqwest::Client;
use serde_json::Value;

use super::HfFileSpec;

pub(super) fn validate_repo_id(repo_id: &str) -> Result<String, String> {
    let repo = repo_id.trim().trim_matches('/');
    if repo.is_empty() {
        return Err("repo_id cannot be empty".to_string());
    }
    if repo.contains('\\')
        || repo.contains('?')
        || repo.contains('#')
        || repo.contains('\0')
        || repo.chars().any(char::is_whitespace)
        || repo
            .split('/')
            .any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(format!("invalid repo_id '{repo_id}'"));
    }
    Ok(repo.to_string())
}

pub(super) fn encode_url_path_segments(rel_path: &str) -> String {
    rel_path
        .split('/')
        .map(|seg| {
            let mut out = String::with_capacity(seg.len());
            for &b in seg.as_bytes() {
                if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
                    out.push(b as char);
                } else {
                    use std::fmt::Write as _;
                    let _ = write!(out, "%{b:02X}");
                }
            }
            out
        })
        .collect::<Vec<_>>()
        .join("/")
}

pub(super) fn build_http_client() -> Result<Client, String> {
    Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .user_agent("dreadnought-clara-soul/0.1")
        .build()
        .map_err(|e| format!("failed to construct HTTP client: {e}"))
}

/// Queries the Hugging Face Hub API for repository files and LFS metadata.
pub async fn list_hf_repo_files(
    client: &Client,
    hub_base_url: &str,
    repo_id: &str,
    hf_token: Option<&str>,
) -> Result<Vec<HfFileSpec>, String> {
    let base = hub_base_url.trim_end_matches('/');
    let repo = validate_repo_id(repo_id)?;
    let url = format!("{base}/api/models/{repo}?blobs=true");
    let mut req = client.get(&url);
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("failed to query Hugging Face API {url}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!(
            "Hugging Face API returned HTTP {status} for {repo}: {body}"
        ));
    }
    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("failed to parse Hugging Face API JSON for {repo}: {e}"))?;
    let siblings = val
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("Hugging Face API response for {repo} missing 'siblings'"))?;

    let mut out = Vec::new();
    for item in siblings {
        let Some(rf) = item.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        // Skip hidden repository files (like `.gitattributes`) quietly, but reject path traversals explicitly.
        let unsafe_path = rf.is_empty()
            || rf.starts_with('/')
            || rf.ends_with('/')
            || rf.contains('\\')
            || rf.contains('\0')
            || Path::new(rf).components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            });
        if unsafe_path {
            return Err(format!("unsafe sibling path returned by Hub API: '{rf}'"));
        }
        let size = item.get("size").and_then(Value::as_u64).or_else(|| {
            item.get("lfs")
                .and_then(|l| l.get("size"))
                .and_then(Value::as_u64)
        });
        let lfs_sha256 = item
            .get("lfs")
            .and_then(|l| l.get("sha256"))
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_lowercase());
        out.push(HfFileSpec {
            rfilename: rf.to_string(),
            size,
            lfs_sha256,
        });
    }
    Ok(out)
}

pub(super) fn validate_partial_content_range(
    header: Option<&str>,
    resume_offset: u64,
    expected_total: Option<u64>,
) -> Result<(), String> {
    let raw = header.ok_or_else(|| "missing Content-Range header on 206 resume".to_string())?;
    let trimmed = raw.trim();
    let rest = trimmed
        .get(..6)
        .filter(|prefix| prefix.eq_ignore_ascii_case("bytes "))
        .map(|_| trimmed[6..].trim())
        .ok_or_else(|| format!("invalid Content-Range unit: '{raw}'"))?;
    let (range_part, total_part) = rest
        .split_once('/')
        .ok_or_else(|| format!("malformed Content-Range '{raw}'"))?;
    let (start_str, end_str) = range_part
        .split_once('-')
        .ok_or_else(|| format!("malformed byte span in Content-Range '{raw}'"))?;
    let start = start_str
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid Content-Range start '{raw}'"))?;
    let end = end_str
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid Content-Range end '{raw}'"))?;
    let total = total_part
        .trim()
        .parse::<u64>()
        .map_err(|_| format!("invalid Content-Range total '{raw}'"))?;
    if start != resume_offset {
        return Err(format!(
            "mismatched Content-Range start {start}; expected {resume_offset}"
        ));
    }
    if end < start || end >= total {
        return Err(format!(
            "invalid Content-Range span {start}-{end}/{total}"
        ));
    }
    if let Some(expected) = expected_total {
        if total != expected {
            return Err(format!(
                "mismatched Content-Range total {total}; expected {expected}"
            ));
        }
    }
    Ok(())
}
