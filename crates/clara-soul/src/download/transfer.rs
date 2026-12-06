use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use reqwest::{Client, StatusCode};
use sha2::{Digest, Sha256};

use super::http::{
    build_http_client, encode_url_path_segments, list_hf_repo_files,
    validate_partial_content_range, validate_repo_id,
};
use super::{
    should_download_file, validate_safe_rel_path, DownloadOptions, HfFileSpec, RepoDownloadReport,
};

/// Synchronously downloads all runtime model files from `repo_id` into `local_dir`.
pub fn download_hf_repo_blocking(
    repo_id: &str,
    local_dir: &Path,
    opts: &DownloadOptions,
) -> Result<RepoDownloadReport, String> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("failed to start async runtime: {e}"))?;
    rt.block_on(download_hf_repo(repo_id, local_dir, opts))
}

/// Downloads runtime model files from `repo_id` into `local_dir`, resuming `.part` files and
/// verifying exact byte size and SHA-256 (for LFS objects) before committing atomically.
pub async fn download_hf_repo(
    repo_id: &str,
    local_dir: &Path,
    opts: &DownloadOptions,
) -> Result<RepoDownloadReport, String> {
    let client = build_http_client()?;
    let all_files = list_hf_repo_files(
        &client,
        &opts.hub_base_url,
        repo_id,
        opts.hf_token.as_deref(),
    )
    .await?;

    let files: Vec<HfFileSpec> = all_files
        .into_iter()
        .filter(|f| should_download_file(&f.rfilename, opts.include_all_files))
        .collect();
    if files.is_empty() {
        return Err(format!(
            "no downloadable model files found in repo '{repo_id}'"
        ));
    }

    fs::create_dir_all(local_dir)
        .map_err(|e| format!("failed to create directory {}: {e}", local_dir.display()))?;

    let base = opts.hub_base_url.trim_end_matches('/');
    let repo = validate_repo_id(repo_id)?;
    let sanitized_token = opts
        .hf_token
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let mut files_downloaded = 0usize;
    let mut files_skipped = 0usize;
    let mut total_bytes = 0u64;

    eprintln!(
        "Downloading {} ({} files) -> {}",
        repo,
        files.len(),
        local_dir.display()
    );

    for (idx, spec) in files.iter().enumerate() {
        let outcome = download_single_file(
            &client,
            base,
            &repo,
            local_dir,
            sanitized_token,
            spec,
            idx,
            files.len(),
        )
        .await?;
        if outcome.skipped {
            files_skipped += 1;
        } else {
            files_downloaded += 1;
        }
        total_bytes += outcome.bytes;
    }

    Ok(RepoDownloadReport {
        repo_id: repo_id.to_string(),
        local_dir: local_dir.to_path_buf(),
        files_downloaded,
        files_skipped,
        total_bytes,
    })
}

struct FileOutcome {
    skipped: bool,
    bytes: u64,
}

#[allow(clippy::too_many_arguments)]
async fn download_single_file(
    client: &Client,
    base: &str,
    repo: &str,
    local_dir: &Path,
    sanitized_token: Option<&str>,
    spec: &HfFileSpec,
    idx: usize,
    total_files: usize,
) -> Result<FileOutcome, String> {
    let rel = validate_safe_rel_path(&spec.rfilename)?;
    let dest = local_dir.join(&rel);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create parent {}: {e}", parent.display()))?;
    }

    if dest.exists() {
        if let Ok(meta) = fs::metadata(&dest) {
            if meta.is_file() && spec.size == Some(meta.len()) {
                eprintln!(
                    "  [{}/{}] {} — skipped ({}, already present)",
                    idx + 1,
                    total_files,
                    spec.rfilename,
                    format_bytes(meta.len())
                );
                return Ok(FileOutcome {
                    skipped: true,
                    bytes: meta.len(),
                });
            }
        }
    }

    let part_name = format!(
        "{}.part",
        dest.file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid target filename {}", dest.display()))?
    );
    let part_path = dest.with_file_name(part_name);

    let mut existing_part_len = fs::metadata(&part_path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| m.len());
    if let (Some(expected), Some(part_len)) = (spec.size, existing_part_len) {
        if part_len == expected {
            let sha_ok = match spec.lfs_sha256 {
                Some(ref expected_sha) => {
                    let actual_sha = bytes_to_hex(&hash_file_prefix(&part_path)?.finalize());
                    actual_sha == *expected_sha
                }
                None => true,
            };
            if sha_ok {
                fs::rename(&part_path, &dest).map_err(|e| {
                    format!(
                        "failed finalizing {} -> {}: {e}",
                        part_path.display(),
                        dest.display()
                    )
                })?;
                eprintln!(
                    "  [{}/{}] {} — finalized existing .part ({}{})",
                    idx + 1,
                    total_files,
                    spec.rfilename,
                    format_bytes(expected),
                    if spec.lfs_sha256.is_some() {
                        ", sha256 ok"
                    } else {
                        ""
                    }
                );
                return Ok(FileOutcome {
                    skipped: false,
                    bytes: expected,
                });
            } else {
                let _ = fs::remove_file(&part_path);
                existing_part_len = None;
            }
        }
    }

    let mut resume_offset = match (spec.size, existing_part_len) {
        (Some(expected), Some(part_len)) if part_len > 0 && part_len < expected => part_len,
        _ => 0,
    };

    let encoded_rfilename = encode_url_path_segments(&spec.rfilename);
    let file_url = format!("{base}/{repo}/resolve/main/{encoded_rfilename}");
    let build_get = |offset: u64| {
        let mut req = client.get(&file_url);
        if let Some(tok) = sanitized_token {
            req = req.bearer_auth(tok);
        }
        if offset > 0 {
            req = req.header("Range", format!("bytes={offset}-"));
        }
        req
    };

    let mut resp = build_get(resume_offset)
        .send()
        .await
        .map_err(|e| format!("failed requesting {file_url}: {e}"))?;
    let mut status = resp.status();
    if resume_offset > 0 && status == StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = fs::remove_file(&part_path);
        resume_offset = 0;
        resp = build_get(0)
            .send()
            .await
            .map_err(|e| format!("failed requesting {file_url}: {e}"))?;
        status = resp.status();
    }
    if !status.is_success() {
        return Err(format!(
            "HTTP {status} downloading '{}' from {file_url}",
            spec.rfilename
        ));
    }
    if status == StatusCode::PARTIAL_CONTENT {
        if resume_offset == 0 {
            return Err(format!(
                "unexpected HTTP 206 Partial Content without Range request for '{}'",
                spec.rfilename
            ));
        }
        let content_range = resp
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|v| v.to_str().ok());
        validate_partial_content_range(content_range, resume_offset, spec.size).map_err(|e| {
            format!(
                "invalid Content-Range on 206 resume for '{}': {e}",
                spec.rfilename
            )
        })?;
    }

    let (mut out_file, mut hasher, mut written): (File, Sha256, u64) =
        if resume_offset > 0 && status == StatusCode::PARTIAL_CONTENT {
            let h = hash_file_prefix(&part_path)?;
            let f = OpenOptions::new()
                .append(true)
                .open(&part_path)
                .map_err(|e| format!("failed opening {} for resume: {e}", part_path.display()))?;
            eprintln!(
                "  [{}/{}] {} — resuming from {}",
                idx + 1,
                total_files,
                spec.rfilename,
                format_bytes(resume_offset)
            );
            (f, h, resume_offset)
        } else {
            let f = File::create(&part_path)
                .map_err(|e| format!("failed creating {}: {e}", part_path.display()))?;
            (f, Sha256::new(), 0)
        };

    let expected_opt = spec.size.or_else(|| {
        resp.content_length().map(|cl| {
            if status == StatusCode::PARTIAL_CONTENT {
                written + cl
            } else {
                cl
            }
        })
    });

    let mut last_report = Instant::now();
    let mut last_report_bytes = written;
    let mut stream = resp.bytes_stream();

    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res
            .map_err(|e| format!("stream error downloading '{}': {e}", spec.rfilename))?;
        hasher.update(&chunk);
        out_file
            .write_all(&chunk)
            .map_err(|e| format!("write error on {}: {e}", part_path.display()))?;
        written += chunk.len() as u64;

        if written - last_report_bytes >= 16 * 1024 * 1024
            || last_report.elapsed() >= Duration::from_secs(2)
        {
            let total_label = expected_opt.map(format_bytes).unwrap_or_else(|| "?".into());
            eprintln!(
                "  [{}/{}] {} — {} / {}",
                idx + 1,
                total_files,
                spec.rfilename,
                format_bytes(written),
                total_label
            );
            last_report = Instant::now();
            last_report_bytes = written;
        }
    }
    out_file
        .flush()
        .map_err(|e| format!("flush error on {}: {e}", part_path.display()))?;
    drop(out_file);

    if let Some(expected) = spec.size {
        if written != expected {
            return Err(format!(
                "incomplete download for '{}': got {} bytes, expected {} bytes (partial file kept at {} for resume)",
                spec.rfilename,
                written,
                expected,
                part_path.display()
            ));
        }
    }

    if let Some(ref expected_sha) = spec.lfs_sha256 {
        let actual_sha = bytes_to_hex(&hasher.finalize());
        if actual_sha != *expected_sha {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 mismatch for '{}': expected {expected_sha}, got {actual_sha} (corrupt .part deleted)",
                spec.rfilename
            ));
        }
    }

    fs::rename(&part_path, &dest).map_err(|e| {
        format!(
            "failed finalizing {} -> {}: {e}",
            part_path.display(),
            dest.display()
        )
    })?;

    eprintln!(
        "  [{}/{}] {} — done ({}{})",
        idx + 1,
        total_files,
        spec.rfilename,
        format_bytes(written),
        if spec.lfs_sha256.is_some() {
            ", sha256 ok"
        } else {
            ""
        }
    );
    Ok(FileOutcome {
        skipped: false,
        bytes: written,
    })
}

fn hash_file_prefix(path: &Path) -> Result<Sha256, String> {
    let f = File::open(path)
        .map_err(|e| format!("failed reading existing partial file {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, f);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("failed hashing partial file {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher)
}

pub(super) fn bytes_to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn format_bytes(n: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let nf = n as f64;
    if nf >= GIB {
        format!("{:.2} GiB", nf / GIB)
    } else if nf >= MIB {
        format!("{:.1} MiB", nf / MIB)
    } else if nf >= KIB {
        format!("{:.1} KiB", nf / KIB)
    } else {
        format!("{n} B")
    }
}
