use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::Value;

use super::{
    activate_profile_session, capture_resource_snapshot, compare_bench_reports, ProfilingOptions,
};

static PROF_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_prof_dir(tag: &str) -> PathBuf {
    let seq = PROF_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "clara_prof_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn profiling_is_disabled_by_default_and_scoped_when_enabled() {
    let dir = temp_prof_dir("scoped");
    let prev = std::env::var("CLARA_PROFILE_DIR").ok();
    if prev.is_none() {
        assert!(ProfilingOptions::from_env("test").is_none());
    }

    let opts = ProfilingOptions::new(dir.clone(), "unit_nested").with_max_events(128);
    let mut session = activate_profile_session(opts);

    {
        let outer = tracing::info_span!(
            target: "clara_soul::test",
            "outer_stage",
            stage = "outer",
            prompt = "SECRET_USER_PII_DO_NOT_RECORD"
        )
        .entered();
        std::thread::sleep(Duration::from_millis(5));
        {
            let _inner = tracing::info_span!(
                target: "clara_soul::test",
                "inner_stage",
                stage = "inner",
                samples = 3u64
            )
            .entered();
            std::thread::sleep(Duration::from_millis(12));
        }
        // Foreign third-party target must be ignored by enabled().
        let _foreign = tracing::info_span!(target: "hyper_util::client", "foreign_span").entered();
        drop(outer);
    }

    assert_eq!(session.active_span_count(), 0);
    let summary = session.flush_and_finish().unwrap();
    assert_eq!(summary.workload, "unit_nested");
    assert_eq!(summary.dropped_events, 0);
    assert_eq!(summary.active_spans_remaining, 0);
    assert_eq!(summary.captured_spans, 2);

    let outer_spot = summary
        .hotspots
        .iter()
        .find(|h| h.name == "outer_stage")
        .unwrap();
    let inner_spot = summary
        .hotspots
        .iter()
        .find(|h| h.name == "inner_stage")
        .unwrap();
    assert!(outer_spot.total_active_ms > inner_spot.self_ms);
    assert!(outer_spot.self_ms < outer_spot.total_active_ms);

    let trace_raw = fs::read_to_string(dir.join("trace.json")).unwrap();
    assert!(!trace_raw.contains("SECRET_USER_PII_DO_NOT_RECORD"));
    assert!(!trace_raw.contains("foreign_span"));
    let trace_json: Value = serde_json::from_str(&trace_raw).unwrap();
    assert_eq!(trace_json["traceEvents"].as_array().unwrap().len(), 2);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn profiling_ring_buffer_caps_events_and_tracks_drops() {
    let dir = temp_prof_dir("ring_cap");
    let mut session = activate_profile_session(
        ProfilingOptions::new(dir.clone(), "ring_test").with_max_events(64),
    );
    for i in 0..90u64 {
        let _s = tracing::info_span!(target: "clara_soul::test", "loop_item", count = i).entered();
    }
    assert_eq!(session.active_span_count(), 0);
    let summary = session.flush_and_finish().unwrap();
    assert_eq!(summary.max_events, 64);
    assert_eq!(summary.captured_spans, 64);
    assert_eq!(summary.dropped_events, 26);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resource_telemetry_and_bench_comparator_work_cleanly() {
    let snap = capture_resource_snapshot();
    assert!(snap.user_cpu_ms >= 0.0);
    assert!(snap.sys_cpu_ms >= 0.0);
    #[cfg(target_os = "linux")]
    assert!(snap.vm_rss_kib.unwrap_or(0) > 0);

    let dir = temp_prof_dir("cmp");
    let base = dir.join("base.json");
    let cand = dir.join("cand.json");
    fs::write(
        &base,
        r#"{"engine":"Dreadnought","measurements":[{"name":"op1","p50_ms":10.0}],"not_run":[]}"#,
    )
    .unwrap();
    fs::write(
        &cand,
        r#"{"engine":"Dreadnought","measurements":[{"name":"op1","p50_ms":11.0}],"not_run":[]}"#,
    )
    .unwrap();
    let cmp_json: Value = serde_json::from_str(&compare_bench_reports(&base, &cand).unwrap()).unwrap();
    let delta = cmp_json["comparisons"][0]["delta_pct"].as_f64().unwrap();
    assert!((delta - 10.0).abs() < 1e-6);

    let _ = fs::remove_dir_all(&dir);
}
