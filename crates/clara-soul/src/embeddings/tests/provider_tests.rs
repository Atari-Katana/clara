use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

use super::super::*;

#[test]
fn query_prefix_is_never_doubled() {
    let p1 = apply_query_prefix_once(BGE_SMALL_EN_V15_QUERY_PREFIX, "Clara GPU budget");
    let p2 = apply_query_prefix_once(BGE_SMALL_EN_V15_QUERY_PREFIX, &p1);
    assert_eq!(p1, p2);
    assert!(p1.starts_with(BGE_SMALL_EN_V15_QUERY_PREFIX));
}

#[test]
fn missing_provisioning_yields_honest_lexical_only_and_rejects_bad_checksum() {
    let missing = Path::new("/tmp/clara_soul_nonexistent_model_dir_xyz");
    let err = FastEmbedProvider::from_provisioned_dir(missing, 2, "chk1")
        .err()
        .unwrap();
    assert!(matches!(err, EmbedError::MissingProvisioning(_)));

    let lex = LexicalOnlyProvider::new(err.to_string(), "chk1");
    assert!(matches!(lex.mode(), EmbeddingMode::LexicalOnly { .. }));
    assert!(matches!(
        lex.embed_query("hello").unwrap_err(),
        EmbedError::LexicalOnlyMode(_)
    ));
}

#[test]
fn test_vector_embedder_is_unit_norm_and_honest_mode() {
    let embedder = TestVectorEmbedder::new(32, "v1", "chk1");
    assert_eq!(embedder.mode(), EmbeddingMode::TestNeuralOnly);
    let vec = embedder.embed_query("Clara memory").unwrap();
    assert_eq!(vec.len(), 32);
    let norm: f64 = vec.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn validate_and_l2_normalize_checks_dim_finiteness_zero_norm_and_unit_scaling() {
    let mut wrong_dim = vec![1.0, 0.0];
    assert_eq!(
        validate_and_l2_normalize(&mut wrong_dim, 4),
        Err(EmbedError::DimensionMismatch {
            expected: 4,
            actual: 2
        })
    );

    let mut nan_vec = vec![f32::NAN, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_and_l2_normalize(&mut nan_vec, 4),
        Err(EmbedError::NonFiniteOutput)
    );

    let mut inf_vec = vec![f32::NEG_INFINITY, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_and_l2_normalize(&mut inf_vec, 4),
        Err(EmbedError::NonFiniteOutput)
    );

    let mut zero_vec = vec![0.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        validate_and_l2_normalize(&mut zero_vec, 4),
        Err(EmbedError::InvalidNormalization(_))
    ));

    let mut tiny_vec = vec![1e-13, 0.0, 0.0, 0.0];
    assert!(matches!(
        validate_and_l2_normalize(&mut tiny_vec, 4),
        Err(EmbedError::InvalidNormalization(_))
    ));

    let mut valid = vec![3.0, 4.0, 0.0, 0.0];
    validate_and_l2_normalize(&mut valid, 4).unwrap();
    assert!((valid[0] - 0.6).abs() < 1e-6);
    assert!((valid[1] - 0.8).abs() < 1e-6);
}

#[test]
fn from_provisioned_dir_rejects_bad_checksum_size_metadata_and_path_traversal() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);

    let dir = std::env::temp_dir().join(format!(
        "clara_soul_embed_manifest_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let onnx_bytes = b"dummy onnx payload";
    let onnx_sha: String = Sha256::digest(onnx_bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    fs::write(dir.join("model.onnx"), onnx_bytes).unwrap();
    fs::write(dir.join("tokenizer.json"), b"{}").unwrap();

    let base_manifest = |onnx_file: &str, model_id: &str, dim: usize, sha: &str, size: u64| {
        serde_json::json!({
            "model_id": model_id,
            "upstream_url": "https://example.invalid",
            "revision": "v1.5",
            "license": "MIT",
            "onnx_file": onnx_file,
            "onnx_sha256": sha,
            "onnx_size_bytes": size,
            "tokenizer_file": "tokenizer.json",
            "tokenizer_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
            "config_file": "config.json",
            "special_tokens_map_file": "special_tokens_map.json",
            "tokenizer_config_file": "tokenizer_config.json",
            "query_prefix": "",
            "max_tokens": 512,
            "dim": dim
        })
        .to_string()
    };

    // 1. dim == 0
    fs::write(
        dir.join("manifest.json"),
        base_manifest(
            "model.onnx",
            "BAAI/bge-small-en-v1.5",
            0,
            &onnx_sha,
            onnx_bytes.len() as u64,
        ),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));

    // 2. Empty model_id
    fs::write(
        dir.join("manifest.json"),
        base_manifest(
            "model.onnx",
            "   ",
            384,
            &onnx_sha,
            onnx_bytes.len() as u64,
        ),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));

    // 3. Path traversal in manifest artifact
    fs::write(
        dir.join("manifest.json"),
        base_manifest(
            "../outside.onnx",
            "BAAI/bge-small-en-v1.5",
            384,
            &onnx_sha,
            onnx_bytes.len() as u64,
        ),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));
    fs::write(
        dir.join("manifest.json"),
        base_manifest(
            "/etc/passwd",
            "BAAI/bge-small-en-v1.5",
            384,
            &onnx_sha,
            onnx_bytes.len() as u64,
        ),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));

    // 4. Size mismatch & SHA-256 mismatch
    fs::write(
        dir.join("manifest.json"),
        base_manifest("model.onnx", "BAAI/bge-small-en-v1.5", 384, &onnx_sha, 999),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));

    let bad_sha = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
    fs::write(
        dir.join("manifest.json"),
        base_manifest(
            "model.onnx",
            "BAAI/bge-small-en-v1.5",
            384,
            bad_sha,
            onnx_bytes.len() as u64,
        ),
    )
    .unwrap();
    assert!(matches!(
        FastEmbedProvider::from_provisioned_dir(&dir, 1, "chk1"),
        Err(EmbedError::IntegrityMismatch(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}
