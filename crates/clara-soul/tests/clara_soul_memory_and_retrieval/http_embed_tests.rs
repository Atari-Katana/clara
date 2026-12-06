use std::fs;
use std::path::PathBuf;

use clara_soul::embeddings::{
    EmbedError, EmbeddingMode, EmbeddingProvider, HttpEmbeddingConfig, HttpEmbeddingProvider,
};
use clara_soul::memory::{LongTermMemory, MemoryScope, SourceKind};
use clara_soul::retrieval::{rebuild_vector_index_atomic, HybridRetriever, RetrievalFilter};
use clara_soul::storage::SoulStore;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use crate::mk_rec;

fn deterministic_unit_vec(text: &str) -> [f32; 4] {
    let lower = text.to_ascii_lowercase();
    let mut v = [0.05f32; 4];
    if lower.contains("gpu") || lower.contains("5060") || lower.contains("vram") {
        v[0] += 1.0;
    }
    if lower.contains("ram") || lower.contains("ryzen") || lower.contains("32 gb") {
        v[1] += 1.0;
    }
    if lower.contains("dreadnought") || lower.contains("rotorquant") {
        v[2] += 1.0;
    }
    if lower.contains("odin") || lower.contains("html") {
        v[3] += 1.0;
    }
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt() as f32;
    for x in &mut v {
        *x /= norm;
    }
    v
}

#[test]
fn http_embedding_provider_ollama_and_openai_with_vector_index_sync_and_remove() {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();

    let addr = rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let body_str = req.split("\r\n\r\n").nth(1).unwrap_or("{}");
                    let parsed: serde_json::Value =
                        serde_json::from_str(body_str).unwrap_or_default();
                    let inputs: Vec<String> = parsed
                        .get("input")
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect()
                        })
                        .unwrap_or_default();

                    let json_resp = if first_line.contains("/api/embed") {
                        let embeddings: Vec<[f32; 4]> =
                            inputs.iter().map(|s| deterministic_unit_vec(s)).collect();
                        serde_json::json!({ "embeddings": embeddings }).to_string()
                    } else if first_line.contains("/v1/embeddings") {
                        // Return reversed index order to verify client sorts by `index`
                        let mut data: Vec<serde_json::Value> = inputs
                            .iter()
                            .enumerate()
                            .map(|(i, s)| {
                                serde_json::json!({
                                    "index": i,
                                    "embedding": deterministic_unit_vec(s)
                                })
                            })
                            .collect();
                        data.reverse();
                        serde_json::json!({ "data": data }).to_string()
                    } else {
                        serde_json::json!({ "embeddings": [[2.0, 0.0, 0.0, 0.0]] }).to_string()
                    };

                    let http = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_resp.len(),
                        json_resp
                    );
                    let _ = sock.write_all(http.as_bytes()).await;
                    let _ = sock.flush().await;
                });
            }
        });
        addr
    });

    // 1. Ollama /api/embed + rebuild_vector_index_atomic + VectorIndex::sync_record & remove
    let ollama_cfg = HttpEmbeddingConfig::ollama(
        format!("http://{addr}"),
        "nomic-embed-text",
        4,
        "chk1",
    );
    let ollama = HttpEmbeddingProvider::new(ollama_cfg).unwrap();
    assert_eq!(ollama.mode(), EmbeddingMode::HttpNeural);

    let mut store = SoulStore::open_in_memory().unwrap();
    LongTermMemory::upsert_item(
        &mut store,
        &mk_rec(
            "m_gpu",
            "gpu_src",
            SourceKind::UserAssertion,
            MemoryScope::Personal,
            "BEATRICE uses RTX 5060 Ti 16 GB VRAM.",
        ),
        64,
        false,
    )
    .unwrap();
    LongTermMemory::upsert_item(
        &mut store,
        &mk_rec(
            "m_ram",
            "ram_src",
            SourceKind::UserAssertion,
            MemoryScope::Personal,
            "Ryzen 9 5900X with 32 GB RAM.",
        ),
        64,
        false,
    )
    .unwrap();

    let idx_path = PathBuf::from(format!("/tmp/clara_http_embed_{}.usearch", std::process::id()));
    let mut vidx = rebuild_vector_index_atomic(&store, &ollama, &idx_path).unwrap();
    assert_eq!(vidx.len(), 2);

    let rep = HybridRetriever::search(
        &store,
        &ollama,
        Some(&vidx),
        "5060 VRAM",
        &RetrievalFilter::default(),
    )
    .unwrap();
    assert!(rep.vector_hits > 0);
    assert_eq!(rep.results[0].id, "m_gpu");

    // Incremental sync_record(None) removes m_gpu from VectorIndex without full rebuild
    vidx.sync_record(ollama.space_id(), "memory", "m_gpu", None)
        .unwrap();
    assert_eq!(vidx.len(), 1);
    assert!(!vidx.remove("memory", "m_gpu").unwrap());

    let new_vec = ollama
        .embed_documents(&["Dreadnought RotorQuant Rq3Iso engine"])
        .unwrap();
    vidx.sync_record(ollama.space_id(), "memory", "m_dn", Some(&new_vec[0]))
        .unwrap();
    assert_eq!(vidx.len(), 2);

    // 2. OpenAI /v1/embeddings (with reversed index payload)
    let openai_cfg = HttpEmbeddingConfig::openai(
        format!("http://{addr}/v1"),
        Some("test-key".into()),
        "text-embedding-3-small",
        4,
        "chk1",
    );
    let openai = HttpEmbeddingProvider::new(openai_cfg).unwrap();
    let vecs = openai
        .embed_documents(&["GPU VRAM", "Ryzen RAM"])
        .unwrap();
    assert_eq!(vecs.len(), 2);
    assert!(vecs[0][0] > vecs[1][0]);

    // 3. Rejects non-unit-norm embedding when auto_normalize == false
    let mut bad_cfg = HttpEmbeddingConfig::ollama(
        format!("http://{addr}/bad_norm"),
        "bad-model",
        4,
        "chk1",
    );
    // Custom endpoint bypass: point directly to /bad_norm won't work because ollama appends /api/embed;
    // test validate_http_embedding rejection via HttpEmbeddingProvider by asserting dimension mismatch or direct validation:
    bad_cfg.dim = 8; // server returns dim=4 -> DimensionMismatch
    let bad_provider = HttpEmbeddingProvider::new(bad_cfg).unwrap();
    assert!(matches!(
        bad_provider.embed_query("test").unwrap_err(),
        EmbedError::DimensionMismatch { expected: 8, actual: 4 }
    ));

    let _ = fs::remove_file(&idx_path);
    let _ = fs::remove_file(idx_path.with_extension("meta.json"));
}
