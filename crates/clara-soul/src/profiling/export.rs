use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{HostToolStatus, ResourceDelta, TraceSpanRecord};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HotspotEntry {
    pub name: String,
    pub calls: usize,
    pub total_active_ms: f64,
    pub self_ms: f64,
    pub avg_active_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub pct_of_wall: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileSummary {
    pub workload: String,
    pub wall_ms: f64,
    pub captured_spans: usize,
    pub dropped_events: u64,
    pub max_events: usize,
    pub active_spans_remaining: usize,
    pub resource_delta: ResourceDelta,
    pub host_tools: Vec<HostToolStatus>,
    pub hotspots: Vec<HotspotEntry>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn build_hotspots(spans: &[TraceSpanRecord], wall_ms: f64) -> Vec<HotspotEntry> {
    let mut grouped: BTreeMap<String, Vec<&TraceSpanRecord>> = BTreeMap::new();
    for s in spans {
        grouped.entry(s.name.clone()).or_default().push(s);
    }

    let mut entries: Vec<HotspotEntry> = grouped
        .into_iter()
        .map(|(name, group)| {
            let calls = group.len();
            let mut active_vals: Vec<f64> = group.iter().map(|s| s.active_ms).collect();
            active_vals.sort_by(|a, b| a.total_cmp(b));
            let total_active_ms: f64 = active_vals.iter().sum();
            let self_ms: f64 = group.iter().map(|s| s.self_ms).sum();
            let pct_of_wall = if wall_ms > 0.0 {
                (self_ms / wall_ms) * 100.0
            } else {
                0.0
            };
            HotspotEntry {
                name,
                calls,
                total_active_ms,
                self_ms,
                avg_active_ms: total_active_ms / calls.max(1) as f64,
                p50_ms: percentile(&active_vals, 0.50),
                p95_ms: percentile(&active_vals, 0.95),
                pct_of_wall,
            }
        })
        .collect();

    entries.sort_by(|a, b| b.self_ms.total_cmp(&a.self_ms));
    entries
}

/// Writes Chrome Trace Event Format (`trace.json`) and aggregated hotspot report (`summary.json`).
pub fn write_profile_artifacts(
    output_dir: &Path,
    summary: &ProfileSummary,
    spans: &[TraceSpanRecord],
) -> std::io::Result<()> {
    fs::create_dir_all(output_dir)?;

    let summary_json = serde_json::to_string_pretty(summary)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(output_dir.join("summary.json"), summary_json)?;

    let pid = std::process::id();
    let trace_events: Vec<Value> = spans
        .iter()
        .map(|s| {
            let mut args = json!(s.args);
            if let Some(obj) = args.as_object_mut() {
                obj.insert("active_ms".into(), json!(s.active_ms));
                obj.insert("self_ms".into(), json!(s.self_ms));
                if let Some(p) = s.parent_id {
                    obj.insert("parent_id".into(), json!(p));
                }
            }
            json!({
                "name": s.name,
                "cat": s.target,
                "ph": "X",
                "ts": s.start_us,
                "dur": (s.wall_ms * 1000.0).max(0.001),
                "pid": pid,
                "tid": s.thread_id,
                "args": args,
            })
        })
        .collect();

    let chrome_trace = json!({
        "displayTimeUnit": "ms",
        "traceEvents": trace_events,
    });
    let trace_json = serde_json::to_string_pretty(&chrome_trace)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    fs::write(output_dir.join("trace.json"), trace_json)?;
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonRow {
    pub name: String,
    pub metric: String,
    pub base_value: f64,
    pub candidate_value: f64,
    pub delta_pct: f64,
}

/// Compares two `bench` or `throughput` JSON reports and returns structured JSON comparison.
pub fn compare_bench_reports(base_path: &Path, cand_path: &Path) -> Result<String, String> {
    let base_raw = fs::read_to_string(base_path)
        .map_err(|e| format!("failed to read {}: {e}", base_path.display()))?;
    let cand_raw = fs::read_to_string(cand_path)
        .map_err(|e| format!("failed to read {}: {e}", cand_path.display()))?;
    let base_val: Value =
        serde_json::from_str(&base_raw).map_err(|e| format!("invalid base JSON: {e}"))?;
    let cand_val: Value =
        serde_json::from_str(&cand_raw).map_err(|e| format!("invalid candidate JSON: {e}"))?;

    let mut rows = Vec::new();
    if let (Some(bm), Some(cm)) = (
        base_val.get("measurements").and_then(Value::as_array),
        cand_val.get("measurements").and_then(Value::as_array),
    ) {
        let cmap: BTreeMap<&str, f64> = cm
            .iter()
            .filter_map(|x| Some((x.get("name")?.as_str()?, x.get("p50_ms")?.as_f64()?)))
            .collect();
        for item in bm {
            if let (Some(name), Some(bv)) = (
                item.get("name").and_then(Value::as_str),
                item.get("p50_ms").and_then(Value::as_f64),
            ) {
                if let Some(&cv) = cmap.get(name) {
                    let delta_pct = if bv != 0.0 {
                        (cv - bv) / bv * 100.0
                    } else {
                        0.0
                    };
                    rows.push(ComparisonRow {
                        name: name.to_string(),
                        metric: "p50_ms".into(),
                        base_value: bv,
                        candidate_value: cv,
                        delta_pct,
                    });
                }
            }
        }
    } else if let (Some(br), Some(cr)) = (
        base_val.get("rows").and_then(Value::as_array),
        cand_val.get("rows").and_then(Value::as_array),
    ) {
        let cmap: BTreeMap<&str, f64> = cr
            .iter()
            .filter_map(|x| {
                Some((
                    x.get("name")?.as_str()?,
                    x.get("primary_rate")?.as_f64()?,
                ))
            })
            .collect();
        for item in br {
            if let (Some(name), Some(bv)) = (
                item.get("name").and_then(Value::as_str),
                item.get("primary_rate").and_then(Value::as_f64),
            ) {
                if let Some(&cv) = cmap.get(name) {
                    let delta_pct = if bv != 0.0 {
                        (cv - bv) / bv * 100.0
                    } else {
                        0.0
                    };
                    rows.push(ComparisonRow {
                        name: name.to_string(),
                        metric: "primary_rate".into(),
                        base_value: bv,
                        candidate_value: cv,
                        delta_pct,
                    });
                }
            }
        }
    } else {
        return Err("unrecognized report JSON schema (expected 'measurements' or 'rows')".into());
    }

    serde_json::to_string_pretty(&json!({ "comparisons": rows })).map_err(|e| e.to_string())
}
