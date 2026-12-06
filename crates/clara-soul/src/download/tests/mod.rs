mod recovery_tests;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::transfer::bytes_to_hex;
use super::*;

pub(super) fn sha256_hex(data: &[u8]) -> String {
    bytes_to_hex(&Sha256::digest(data))
}

pub(super) fn spawn_mock_hub(
    api_json: String,
    files: HashMap<String, Vec<u8>>,
    serve_count: usize,
) -> String {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let addr = listener.local_addr().unwrap();
    let api_json = Arc::new(api_json);
    let files = Arc::new(files);

    std::thread::spawn(move || {
        rt.block_on(async move {
            for _ in 0..serve_count {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 8192];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req_str = String::from_utf8_lossy(&buf[..n]);
                let mut lines = req_str.lines();
                let first_line = lines.next().unwrap_or("");
                let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                let range_start = lines.find_map(|l| {
                    let lower = l.to_ascii_lowercase();
                    lower
                        .strip_prefix("range: bytes=")
                        .and_then(|v| v.split('-').next())
                        .and_then(|v| v.trim().parse::<usize>().ok())
                });

                if path.starts_with("/api/models/") {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        api_json.len(),
                        api_json
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if let Some((_, fname)) = path.split_once("/resolve/main/") {
                    if let Some(payload) = files.get(fname) {
                        if let Some(start) = range_start {
                            let slice = &payload[start.min(payload.len())..];
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nConnection: close\r\n\r\n",
                                slice.len(),
                                start,
                                payload.len().saturating_sub(1),
                                payload.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            let _ = stream.write_all(slice).await;
                        } else {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes()).await;
                            let _ = stream.write_all(payload).await;
                        }
                    } else {
                        let _ = stream
                            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                            .await;
                    }
                } else {
                    let _ = stream
                        .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
                        .await;
                }
                let _ = stream.flush().await;
            }
        });
    });

    format!("http://{addr}")
}

pub(super) fn temp_dir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("clara_dl_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn downloads_resumes_skips_and_verifies_sha256() {
    let dir = temp_dir("resume_ok");
    let cfg_bytes = br#"{"vocab_size":48}"#.to_vec();
    let weights_bytes = b"BF16_SAFETENSORS_MOCK_PAYLOAD_0123456789ABCDEF".to_vec();
    let weights_sha = sha256_hex(&weights_bytes);

    let api_json = serde_json::json!({
        "siblings": [
            { "rfilename": ".gitattributes", "size": 10 },
            { "rfilename": "README.md", "size": 20 },
            { "rfilename": "config.json", "size": cfg_bytes.len() },
            { "rfilename": "model.safetensors", "size": weights_bytes.len(), "lfs": { "sha256": weights_sha } }
        ]
    })
    .to_string();

    let mut map = HashMap::new();
    map.insert("config.json".to_string(), cfg_bytes.clone());
    map.insert("model.safetensors".to_string(), weights_bytes.clone());

    // Pre-seed a truncated `.part` file to verify 206 Partial Content resume + combined SHA-256
    fs::write(dir.join("model.safetensors.part"), &weights_bytes[..12]).unwrap();

    let base = spawn_mock_hub(api_json, map, 4);
    let opts = DownloadOptions {
        hub_base_url: base,
        hf_token: None,
        include_all_files: false,
    };

    let report1 = download_hf_repo_blocking("org/test-model", &dir, &opts).unwrap();
    assert_eq!(report1.files_downloaded, 2);
    assert_eq!(report1.files_skipped, 0);
    assert_eq!(fs::read(dir.join("config.json")).unwrap(), cfg_bytes);
    assert_eq!(
        fs::read(dir.join("model.safetensors")).unwrap(),
        weights_bytes
    );
    assert!(!dir.join("model.safetensors.part").exists());
    assert!(!dir.join("README.md").exists());

    // Second run skips already-downloaded files via API size match (1 API request)
    let report2 = download_hf_repo_blocking("org/test-model", &dir, &opts).unwrap();
    assert_eq!(report2.files_downloaded, 0);
    assert_eq!(report2.files_skipped, 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_sha256_mismatch_and_path_traversal() {
    assert!(validate_safe_rel_path("../evil.safetensors").is_err());
    assert!(validate_safe_rel_path("/etc/passwd").is_err());
    assert!(validate_safe_rel_path(".gitattributes").is_err());
    assert!(validate_safe_rel_path("config.json").is_ok());

    let dir = temp_dir("sha_fail");
    let bad_payload = b"CORRUPTED_BYTES".to_vec();
    let api_json = serde_json::json!({
        "siblings": [
            {
                "rfilename": "model.safetensors",
                "size": bad_payload.len(),
                "lfs": { "sha256": "0000000000000000000000000000000000000000000000000000000000000000" }
            }
        ]
    })
    .to_string();
    let mut map = HashMap::new();
    map.insert("model.safetensors".to_string(), bad_payload);
    let base = spawn_mock_hub(api_json, map, 2);
    let opts = DownloadOptions {
        hub_base_url: base,
        hf_token: None,
        include_all_files: false,
    };
    let err = download_hf_repo_blocking("org/bad", &dir, &opts).unwrap_err();
    assert!(err.contains("SHA-256 mismatch"), "unexpected err: {err}");
    assert!(!dir.join("model.safetensors").exists());
    assert!(!dir.join("model.safetensors.part").exists());

    // Unsafe traversal returned by API fails cleanly
    let evil_api = serde_json::json!({
        "siblings": [ { "rfilename": "../evil.safetensors", "size": 4 } ]
    })
    .to_string();
    let base_evil = spawn_mock_hub(evil_api, HashMap::new(), 1);
    let opts_evil = DownloadOptions {
        hub_base_url: base_evil,
        hf_token: None,
        include_all_files: false,
    };
    assert!(download_hf_repo_blocking("org/evil", &dir, &opts_evil).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn downloads_zero_byte_file_without_existing_part() {
    let dir = temp_dir("zero_byte");
    let empty_sha = sha256_hex(&[]);
    let api_json = serde_json::json!({
        "siblings": [
            { "rfilename": "LICENSE", "size": 0 },
            { "rfilename": "empty.safetensors", "size": 0, "lfs": { "sha256": empty_sha } }
        ]
    })
    .to_string();

    let mut map = HashMap::new();
    map.insert("LICENSE".to_string(), Vec::new());
    map.insert("empty.safetensors".to_string(), Vec::new());

    let base = spawn_mock_hub(api_json, map, 3);
    let opts = DownloadOptions {
        hub_base_url: base,
        hf_token: None,
        include_all_files: false,
    };

    let rep = download_hf_repo_blocking("org/empty-files", &dir, &opts).unwrap();
    assert_eq!(rep.files_downloaded, 2);
    assert_eq!(rep.total_bytes, 0);
    assert_eq!(fs::read(dir.join("LICENSE")).unwrap(), Vec::<u8>::new());
    assert_eq!(
        fs::read(dir.join("empty.safetensors")).unwrap(),
        Vec::<u8>::new()
    );
    assert!(!dir.join("LICENSE.part").exists());
    assert!(!dir.join("empty.safetensors.part").exists());

    let _ = fs::remove_dir_all(&dir);
}
