use std::fs;

use super::{percentile, run_benchmarks, summarize, temp_bench_dir};

#[test]
fn temp_bench_dir_generates_distinct_paths_per_call() {
    let d1 = temp_bench_dir("uniq");
    let d2 = temp_bench_dir("uniq");
    assert_ne!(d1, d2);
    assert!(d1.exists() && d2.exists());
    let _ = fs::remove_dir_all(&d1);
    let _ = fs::remove_dir_all(&d2);
}

#[test]
fn percentile_and_summarize_handle_empty_single_and_unsorted_inputs() {
    assert_eq!(percentile(&[], 0.50), 0.0);
    assert_eq!(percentile(&[42.0], 0.95), 42.0);
    let s = summarize("test_metric", vec![50.0, 10.0, 30.0, 20.0, 40.0], 1, "ok".into());
    assert_eq!(s.samples, 5);
    assert_eq!(s.errors, 1);
    assert_eq!(s.p50_ms, 30.0);
    assert_eq!(s.p95_ms, 50.0);
}

#[test]
fn run_benchmarks_smoke_covers_all_core_and_test_utils_measurements() {
    let report = run_benchmarks(1);
    assert_eq!(report.engine, "Dreadnought + ClaraSoul");
    assert!(report.measurements.iter().all(|m| m.errors == 0 && m.samples >= 5));
    for expected in [
        "direct_dreadnought_baseline_ar",
        "dreadnought_unified_rq3iso_eagle3_radix",
        "lz4_encode_200_records",
        "lz4_decode_200_records",
        "dreadnought_bpe_tokenizer_roundtrip",
        "dreadnought_safetensors_roundtrip",
        "warm_10k_chunk_fts5_retrieval",
        "warm_10k_chunk_hybrid_retrieval",
        "soul_coordinator_dreadnought_baseline",
        "soul_coordinator_beacon_streaming_dreadnought",
    ] {
        assert!(
            report.measurements.iter().any(|m| m.name == expected),
            "missing benchmark measurement: {expected}"
        );
    }
    let fts = report
        .measurements
        .iter()
        .find(|m| m.name == "warm_10k_chunk_fts5_retrieval")
        .unwrap();
    assert_eq!(fts.extra, "found_target=true");
    let hybrid = report
        .measurements
        .iter()
        .find(|m| m.name == "warm_10k_chunk_hybrid_retrieval")
        .unwrap();
    assert_eq!(hybrid.extra, "found_target=true");
}
