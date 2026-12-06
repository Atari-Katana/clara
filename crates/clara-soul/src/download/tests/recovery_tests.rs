use std::collections::HashMap;
use std::fs;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::super::http::{
    encode_url_path_segments, validate_partial_content_range, validate_repo_id,
};
use super::super::*;
use super::{sha256_hex, spawn_mock_hub, temp_dir};

#[test]
fn validates_paths_content_range_and_416_or_complete_part_recovery() {
    // Valid filenames containing `..` are allowed while traversal / trailing slash / NUL are rejected.
    assert!(validate_safe_rel_path("model..v2.safetensors").is_ok());
    assert!(validate_safe_rel_path("subdir/").is_err());
    assert!(validate_safe_rel_path("bad\0name.json").is_err());
    assert!(validate_repo_id("org/..").is_err());
    assert!(validate_repo_id("org/model?x=1").is_err());
    assert!(validate_repo_id("Qwen/Qwen3-4B-Instruct-2507").is_ok());
    assert_eq!(
        encode_url_path_segments("sub dir/model#1.safetensors"),
        "sub%20dir/model%231.safetensors"
    );

    // 1. Filenames with `..` in the middle (not ParentDir) pass list_hf_repo_files & download.
    let dir = temp_dir("dotdot_and_recovery");
    let cfg_bytes = br#"{"vocab_size":32}"#.to_vec();
    let api_json = serde_json::json!({
        "siblings": [
            { "rfilename": "model..v2.safetensors", "size": cfg_bytes.len() }
        ]
    })
    .to_string();
    let mut map = HashMap::new();
    map.insert("model..v2.safetensors".to_string(), cfg_bytes.clone());
    let base = spawn_mock_hub(api_json, map, 2);
    let opts = DownloadOptions {
        hub_base_url: base,
        hf_token: Some("   ".to_string()),
        include_all_files: false,
    };
    let rep = download_hf_repo_blocking("org/test-dots", &dir, &opts).unwrap();
    assert_eq!(rep.files_downloaded, 1);
    assert_eq!(
        fs::read(dir.join("model..v2.safetensors")).unwrap(),
        cfg_bytes
    );

    // 2. Pre-existing complete .part file with valid SHA-256 finalizes without HTTP GET.
    let complete_dir = temp_dir("complete_part");
    let weights = b"COMPLETE_SAFETENSORS_BYTES".to_vec();
    let weights_sha = sha256_hex(&weights);
    fs::write(complete_dir.join("model.safetensors.part"), &weights).unwrap();
    let complete_api = serde_json::json!({
        "siblings": [
            { "rfilename": "model.safetensors", "size": weights.len(), "lfs": { "sha256": weights_sha } }
        ]
    })
    .to_string();
    let base_complete = spawn_mock_hub(complete_api, HashMap::new(), 1);
    let rep_complete = download_hf_repo_blocking(
        "org/complete",
        &complete_dir,
        &DownloadOptions {
            hub_base_url: base_complete,
            hf_token: None,
            include_all_files: false,
        },
    )
    .unwrap();
    assert_eq!(rep_complete.files_downloaded, 1);
    assert_eq!(
        fs::read(complete_dir.join("model.safetensors")).unwrap(),
        weights
    );
    assert!(!complete_dir.join("model.safetensors.part").exists());

    // 3. Mismatched Content-Range on 206 Partial Content fails cleanly instead of corrupting non-LFS file.
    let cr_dir = temp_dir("bad_content_range");
    fs::write(cr_dir.join("config.json.part"), b"{\"a\":").unwrap();
    let cr_api = serde_json::json!({
        "siblings": [{ "rfilename": "config.json", "size": 12 }]
    })
    .to_string();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let cr_addr = listener.local_addr().unwrap();
    let cr_api_clone = cr_api.clone();
    std::thread::spawn(move || {
        rt.block_on(async move {
            for i in 0..2 {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                let resp = if i == 0 {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        cr_api_clone.len(),
                        cr_api_clone
                    )
                } else {
                    // Misaligned Content-Range (starts at 0 instead of 5)
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: 7\r\nContent-Range: bytes 0-6/12\r\nConnection: close\r\n\r\n1234567".to_string()
                };
                let _ = stream.write_all(resp.as_bytes()).await;
                let _ = stream.flush().await;
            }
        });
    });
    let err = download_hf_repo_blocking(
        "org/bad-cr",
        &cr_dir,
        &DownloadOptions {
            hub_base_url: format!("http://{cr_addr}"),
            hf_token: None,
            include_all_files: false,
        },
    )
    .unwrap_err();
    assert!(err.contains("Content-Range"), "unexpected err: {err}");
    assert!(!cr_dir.join("config.json").exists());

    // 4. 416 Range Not Satisfiable recovers by clearing .part and retrying full GET.
    let r416_dir = temp_dir("recover_416");
    let full_cfg = br#"{"vocab_size":99}"#.to_vec();
    fs::write(r416_dir.join("config.json.part"), b"stale").unwrap();
    let r416_api = serde_json::json!({
        "siblings": [{ "rfilename": "config.json", "size": full_cfg.len() }]
    })
    .to_string();
    let rt2 = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let listener2 = rt2.block_on(TcpListener::bind("127.0.0.1:0")).unwrap();
    let r416_addr = listener2.local_addr().unwrap();
    let full_cfg_clone = full_cfg.clone();
    std::thread::spawn(move || {
        rt2.block_on(async move {
            for i in 0..3 {
                let Ok((mut stream, _)) = listener2.accept().await else {
                    break;
                };
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf).await;
                if i == 0 {
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        r416_api.len(),
                        r416_api
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                } else if i == 1 {
                    let _ = stream
                        .write_all(b"HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                        .await;
                } else {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        full_cfg_clone.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes()).await;
                    let _ = stream.write_all(&full_cfg_clone).await;
                }
                let _ = stream.flush().await;
            }
        });
    });
    let rep_416 = download_hf_repo_blocking(
        "org/r416",
        &r416_dir,
        &DownloadOptions {
            hub_base_url: format!("http://{r416_addr}"),
            hf_token: None,
            include_all_files: false,
        },
    )
    .unwrap();
    assert_eq!(rep_416.files_downloaded, 1);
    assert_eq!(fs::read(r416_dir.join("config.json")).unwrap(), full_cfg);

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&complete_dir);
    let _ = fs::remove_dir_all(&cr_dir);
    let _ = fs::remove_dir_all(&r416_dir);
}

#[test]
fn validate_partial_content_range_checks_bounds_and_total() {
    assert!(validate_partial_content_range(Some("bytes 12-99/100"), 12, Some(100)).is_ok());
    assert!(validate_partial_content_range(Some("Bytes 12-19/20"), 12, None).is_ok());
    assert!(validate_partial_content_range(None, 12, Some(100)).is_err());
    assert!(validate_partial_content_range(Some("bytes 12-99/*"), 12, Some(100)).is_err());
    assert!(validate_partial_content_range(Some("bytes 12-99/99"), 12, Some(100)).is_err());
    assert!(validate_partial_content_range(Some("bytes 12-100/100"), 12, Some(100)).is_err());
    assert!(validate_partial_content_range(Some("bytes 12-11/100"), 12, Some(100)).is_err());
    assert!(validate_partial_content_range(Some("bytes 120-199/200"), 12, Some(200)).is_err());
}
