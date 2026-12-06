use super::super::*;
use super::spawn_mock_http_server;

#[test]
fn validate_http_embedding_checks_dim_finiteness_and_l2_norm() {
    let mut wrong_dim = vec![1.0, 0.0];
    assert_eq!(
        validate_http_embedding(&mut wrong_dim, 4, true, false),
        Err(EmbedError::DimensionMismatch {
            expected: 4,
            actual: 2
        })
    );

    let mut nan_vec = vec![f32::NAN, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_http_embedding(&mut nan_vec, 4, true, false),
        Err(EmbedError::NonFiniteOutput)
    );

    let mut inf_vec = vec![f32::INFINITY, 0.0, 0.0, 0.0];
    assert_eq!(
        validate_http_embedding(&mut inf_vec, 4, true, false),
        Err(EmbedError::NonFiniteOutput)
    );

    let mut zero_vec = vec![0.0, 0.0, 0.0, 0.0];
    assert!(matches!(
        validate_http_embedding(&mut zero_vec, 4, true, false),
        Err(EmbedError::InvalidNormalization(_))
    ));
    assert!(matches!(
        validate_http_embedding(&mut zero_vec, 4, true, true),
        Err(EmbedError::InvalidNormalization(_))
    ));

    let mut unnorm = vec![3.0, 4.0, 0.0, 0.0];
    assert!(matches!(
        validate_http_embedding(&mut unnorm, 4, true, false),
        Err(EmbedError::InvalidNormalization(_))
    ));
    validate_http_embedding(&mut unnorm, 4, true, true).unwrap();
    assert!((unnorm[0] - 0.6).abs() < 1e-6);
    assert!((unnorm[1] - 0.8).abs() < 1e-6);
}

#[test]
fn http_embedding_provider_ollama_and_openai_mock_roundtrip() {
    let (ollama_url, ollama_srv) = spawn_mock_http_server(vec![
        (
            "200 OK",
            r#"{"model":"nomic-embed-text","embeddings":[[0.6,0.8,0.0,0.0]]}"#.to_string(),
        ),
        (
            "200 OK",
            r#"{"model":"nomic-embed-text","embeddings":[[1.0,0.0,0.0,0.0],[0.0,1.0,0.0,0.0]]}"#
                .to_string(),
        ),
    ]);

    let mut ollama_cfg =
        HttpEmbeddingConfig::ollama(&ollama_url, "nomic-embed-text", 4, "chk_http");
    ollama_cfg.revision = "rev2".to_string();
    ollama_cfg.tokenizer_rev = "nomic_wp_v1".to_string();
    ollama_cfg.query_prefix = "search_query: ".to_string();

    let ollama = HttpEmbeddingProvider::new(ollama_cfg).unwrap();
    assert_eq!(ollama.mode(), EmbeddingMode::HttpNeural);
    assert_eq!(
        ollama.endpoint_url(),
        format!("{ollama_url}/api/embed")
    );
    assert_eq!(
        ollama.space_id().space_key(),
        "http_ollama|nomic-embed-text|rev2|d=4|cosine|norm=true|tok=nomic_wp_v1|chk=chk_http"
    );

    let qv = ollama.embed_query("GPU memory").unwrap();
    assert_eq!(qv, vec![0.6, 0.8, 0.0, 0.0]);
    let dvs = ollama.embed_documents(&["doc one", "doc two"]).unwrap();
    assert_eq!(
        dvs,
        vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]]
    );

    let reqs = ollama_srv.join().unwrap();
    assert!(reqs[0].request_line.starts_with("POST /api/embed "));
    let body0: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
    assert_eq!(
        body0["input"],
        serde_json::json!(["search_query: GPU memory"])
    );
    let body1: serde_json::Value = serde_json::from_str(&reqs[1].body).unwrap();
    assert_eq!(body1["input"], serde_json::json!(["doc one", "doc two"]));

    // OpenAI protocol with out-of-order indices and bearer auth
    let (openai_url, openai_srv) = spawn_mock_http_server(vec![(
        "200 OK",
        r#"{"object":"list","data":[{"object":"embedding","index":1,"embedding":[0.0,0.0,1.0,0.0]},{"object":"embedding","index":0,"embedding":[0.0,0.6,0.8,0.0]}],"model":"text-embedding-3-small"}"#.to_string(),
    )]);

    let openai_cfg = HttpEmbeddingConfig::openai(
        format!("{openai_url}/v1"),
        Some("sk-test-token".to_string()),
        "text-embedding-3-small",
        4,
        "chk_http",
    );
    let openai = HttpEmbeddingProvider::new(openai_cfg).unwrap();
    assert_eq!(
        openai.endpoint_url(),
        format!("{openai_url}/v1/embeddings")
    );
    let oai_vecs = openai.embed_documents(&["first", "second"]).unwrap();
    assert_eq!(
        oai_vecs,
        vec![vec![0.0, 0.6, 0.8, 0.0], vec![0.0, 0.0, 1.0, 0.0]]
    );
    let oai_reqs = openai_srv.join().unwrap();
    assert!(oai_reqs[0].request_line.starts_with("POST /v1/embeddings "));
    assert!(oai_reqs[0]
        .headers
        .to_ascii_lowercase()
        .contains("authorization: bearer sk-test-token"));
}

#[test]
fn http_embedding_provider_rejects_invalid_remote_outputs() {
    let (url, srv) = spawn_mock_http_server(vec![
        // 1. Dimension mismatch (3 vs 4)
        (
            "200 OK",
            r#"{"embeddings":[[1.0,0.0,0.0]]}"#.to_string(),
        ),
        // 2. Non-finite output (1e39 overflows f32 to Inf)
        (
            "200 OK",
            r#"{"embeddings":[[1e39,0.0,0.0,0.0]]}"#.to_string(),
        ),
        // 3. Zero-norm vector
        (
            "200 OK",
            r#"{"embeddings":[[0.0,0.0,0.0,0.0]]}"#.to_string(),
        ),
        // 4. Non-unit L2 norm
        (
            "200 OK",
            r#"{"embeddings":[[2.0,0.0,0.0,0.0]]}"#.to_string(),
        ),
        // 5. Upstream HTTP error
        (
            "500 Internal Server Error",
            r#"{"error":"backend unavailable"}"#.to_string(),
        ),
    ]);

    let cfg = HttpEmbeddingConfig::ollama(&url, "nomic-embed-text", 4, "chk1");
    let provider = HttpEmbeddingProvider::new(cfg).unwrap();

    assert_eq!(
        provider.embed_query("dim"),
        Err(EmbedError::DimensionMismatch {
            expected: 4,
            actual: 3
        })
    );
    assert_eq!(
        provider.embed_query("inf"),
        Err(EmbedError::NonFiniteOutput)
    );
    assert!(matches!(
        provider.embed_query("zero"),
        Err(EmbedError::InvalidNormalization(_))
    ));
    assert!(matches!(
        provider.embed_query("unnorm"),
        Err(EmbedError::InvalidNormalization(_))
    ));
    assert!(matches!(
        provider.embed_query("err500"),
        Err(EmbedError::Runtime(_))
    ));

    let _ = srv.join().unwrap();
}

#[tokio::test]
async fn http_embedding_provider_works_inside_tokio_runtime() {
    let (url, srv) = spawn_mock_http_server(vec![(
        "200 OK",
        r#"{"embeddings":[[0.0,0.0,0.6,0.8]]}"#.to_string(),
    )]);
    let cfg = HttpEmbeddingConfig::ollama(&url, "nomic-embed-text", 4, "chk1");
    let provider = HttpEmbeddingProvider::new(cfg).unwrap();
    let vec = provider.embed_query("inside tokio").unwrap();
    assert_eq!(vec, vec![0.0, 0.0, 0.6, 0.8]);
    let _ = srv.join().unwrap();
}

#[test]
fn http_embedding_provider_validates_config_and_empty_batch() {
    let mut bad_url = HttpEmbeddingConfig::ollama("ftp://localhost:11434", "nomic", 4, "chk1");
    assert!(matches!(
        HttpEmbeddingProvider::new(bad_url.clone()),
        Err(EmbedError::Runtime(_))
    ));
    bad_url.base_url = "http://127.0.0.1:11434".to_string();
    bad_url.model_id = "  ".to_string();
    assert!(matches!(
        HttpEmbeddingProvider::new(bad_url.clone()),
        Err(EmbedError::Runtime(_))
    ));
    bad_url.model_id = "nomic".to_string();
    bad_url.dim = 0;
    assert!(matches!(
        HttpEmbeddingProvider::new(bad_url.clone()),
        Err(EmbedError::Runtime(_))
    ));
    bad_url.dim = 4;
    bad_url.timeout_ms = 0;
    assert!(matches!(
        HttpEmbeddingProvider::new(bad_url.clone()),
        Err(EmbedError::Runtime(_))
    ));
    bad_url.timeout_ms = 1000;
    bad_url.normalized = false;
    bad_url.auto_normalize = true;
    assert!(matches!(
        HttpEmbeddingProvider::new(bad_url),
        Err(EmbedError::Runtime(_))
    ));

    let ok_cfg = HttpEmbeddingConfig::ollama("http://127.0.0.1:11434", "nomic", 4, "chk1");
    let provider = HttpEmbeddingProvider::new(ok_cfg).unwrap();
    assert!(provider.embed_documents(&[]).unwrap().is_empty());
}

#[test]
fn http_embedding_provider_chunks_large_batches_and_checks_openai_indices() {
    let batch1: Vec<[f32; 4]> = (0..64).map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
    let batch2: Vec<[f32; 4]> = (0..6).map(|_| [0.0, 1.0, 0.0, 0.0]).collect();
    let (ollama_url, ollama_srv) = spawn_mock_http_server(vec![
        (
            "200 OK",
            serde_json::json!({ "embeddings": batch1 }).to_string(),
        ),
        (
            "200 OK",
            serde_json::json!({ "embeddings": batch2 }).to_string(),
        ),
    ]);

    let ollama_cfg = HttpEmbeddingConfig::ollama(&ollama_url, "nomic-embed-text", 4, "chk1");
    let ollama = HttpEmbeddingProvider::new(ollama_cfg).unwrap();
    let docs: Vec<String> = (0..70).map(|i| format!("doc {i}")).collect();
    let doc_refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let vecs = ollama.embed_documents(&doc_refs).unwrap();
    assert_eq!(vecs.len(), 70);
    assert_eq!(vecs[0], vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(vecs[63], vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(vecs[64], vec![0.0, 1.0, 0.0, 0.0]);
    assert_eq!(vecs[69], vec![0.0, 1.0, 0.0, 0.0]);

    let reqs = ollama_srv.join().unwrap();
    assert_eq!(reqs.len(), 2);
    let b0: serde_json::Value = serde_json::from_str(&reqs[0].body).unwrap();
    let b1: serde_json::Value = serde_json::from_str(&reqs[1].body).unwrap();
    assert_eq!(b0["input"].as_array().unwrap().len(), 64);
    assert_eq!(b1["input"].as_array().unwrap().len(), 6);

    // OpenAI out-of-bounds index, duplicate index, and count mismatch rejection
    let (openai_url, openai_srv) = spawn_mock_http_server(vec![
        (
            "200 OK",
            r#"{"data":[{"index":2,"embedding":[1.0,0.0,0.0,0.0]},{"index":0,"embedding":[0.0,1.0,0.0,0.0]}]}"#.to_string(),
        ),
        (
            "200 OK",
            r#"{"data":[{"index":0,"embedding":[1.0,0.0,0.0,0.0]},{"index":0,"embedding":[0.0,1.0,0.0,0.0]}]}"#.to_string(),
        ),
        (
            "200 OK",
            r#"{"data":[{"index":0,"embedding":[1.0,0.0,0.0,0.0]}]}"#.to_string(),
        ),
    ]);
    let openai_cfg = HttpEmbeddingConfig::openai(
        format!("{openai_url}/v1"),
        None,
        "text-embedding-3-small",
        4,
        "chk1",
    );
    let openai = HttpEmbeddingProvider::new(openai_cfg).unwrap();
    assert!(matches!(
        openai.embed_documents(&["a", "b"]),
        Err(EmbedError::Runtime(_))
    ));
    assert!(matches!(
        openai.embed_documents(&["a", "b"]),
        Err(EmbedError::Runtime(_))
    ));
    assert!(matches!(
        openai.embed_documents(&["a", "b"]),
        Err(EmbedError::Runtime(_))
    ));
    let _ = openai_srv.join().unwrap();
}
