//! Repeatable BEATRICE benchmark harness measuring Dreadnought, 4-layer memory,
//! LZ4 codec breakdown, 10,000-chunk warm retrieval, beacons, CoVe, and concurrent ingestion.

mod corpus_latency;
mod latency;
mod throughput;
mod throughput_soul;

#[cfg(test)]
mod tests;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use dreadnought_rotorquant::Mode as RotorQuantMode;
use serde::{Deserialize, Serialize};

use crate::adapter::{DreadnoughtInferenceBackend, SharedInferenceScheduler};
use crate::config::{BeaconSettings, PersonaManager, SoulConfig, VerificationSettings};
use crate::coordinator::SoulCoordinator;
use crate::embeddings::{EmbeddingProvider, LexicalOnlyProvider};
use crate::storage::SoulStore;

pub use latency::run_benchmarks;
pub use throughput::run_throughput_benchmarks;

static BENCH_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummary {
    pub name: String,
    pub samples: usize,
    pub errors: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub extra: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NotRunEntry {
    pub name: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub engine: String,
    pub measurements: Vec<LatencySummary>,
    pub not_run: Vec<NotRunEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThroughputRow {
    pub name: String,
    pub samples: usize,
    pub elapsed_ms: f64,
    pub primary_rate: f64,
    pub primary_unit: String,
    pub secondary_metric: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThroughputReport {
    pub engine: String,
    pub rows: Vec<ThroughputRow>,
    pub not_run: Vec<NotRunEntry>,
}

pub(super) fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(super) fn summarize(
    name: &str,
    mut ms: Vec<f64>,
    errors: usize,
    extra: String,
) -> LatencySummary {
    ms.sort_by(|a, b| a.total_cmp(b));
    LatencySummary {
        name: name.to_string(),
        samples: ms.len(),
        errors,
        p50_ms: percentile(&ms, 0.50),
        p95_ms: percentile(&ms, 0.95),
        extra,
    }
}

pub(super) fn make_dreadnought_coord(
    cfg_dir: &std::path::Path,
    ver_mode: &str,
    beacons: bool,
) -> SoulCoordinator {
    let cfg = SoulConfig {
        verification: VerificationSettings {
            mode: ver_mode.into(),
            ..Default::default()
        },
        beacons: BeaconSettings {
            enabled: beacons,
            ..Default::default()
        },
        ..Default::default()
    };
    let store = SoulStore::open_in_memory().unwrap();
    let backend = Arc::new(DreadnoughtInferenceBackend::new(
        RotorQuantMode::Rq3Iso,
        42,
        777,
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    let embedder: Arc<dyn EmbeddingProvider> =
        Arc::new(LexicalOnlyProvider::new("benchmark", "chk1"));
    SoulCoordinator::new(
        cfg,
        store,
        PersonaManager::load(cfg_dir.to_path_buf(), "personality.toml", None),
        embedder,
        None,
        sched,
    )
}

pub(super) fn temp_bench_dir(tag: &str) -> PathBuf {
    let seq = BENCH_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let p = std::env::temp_dir().join(format!(
        "clara_soul_bench_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).unwrap();
    p
}
