//! Opt-in profiling runtime, scoped `tracing` subscriber, process telemetry, and artifact export.
//!
//! Disabled by default unless `--profile-out <dir>` or `CLARA_PROFILE_DIR=<dir>` is provided.

mod export;
mod subscriber;
mod telemetry;

#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tracing::dispatcher::{self, DefaultGuard, Dispatch};

pub use self::export::{
    compare_bench_reports, write_profile_artifacts, HotspotEntry, ProfileSummary,
};
pub use self::subscriber::{ClaraProfileSubscriber, TraceSpanRecord};
pub use self::telemetry::{
    capture_resource_snapshot, detect_host_profiling_tools, HostToolStatus, ResourceDelta,
    ResourceSnapshot,
};

pub const DEFAULT_MAX_PROFILE_EVENTS: usize = 65_536;
pub const MIN_PROFILE_EVENTS: usize = 64;
pub const MAX_PROFILE_EVENTS: usize = 262_144;

/// Opt-in configuration for one profiling session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProfilingOptions {
    pub output_dir: PathBuf,
    pub max_events: usize,
    pub workload_label: String,
}

impl ProfilingOptions {
    pub fn new(output_dir: PathBuf, workload_label: impl Into<String>) -> Self {
        Self {
            output_dir,
            max_events: DEFAULT_MAX_PROFILE_EVENTS,
            workload_label: workload_label.into(),
        }
    }

    pub fn with_max_events(mut self, max_events: usize) -> Self {
        self.max_events = clamp_max_events(max_events);
        self
    }

    /// Reads opt-in profiling settings from `CLARA_PROFILE_DIR` and `CLARA_PROFILE_MAX_EVENTS`.
    /// Returns `None` when unset or empty so default runs incur zero profiling overhead.
    pub fn from_env(workload_label: &str) -> Option<Self> {
        let dir = std::env::var("CLARA_PROFILE_DIR").ok()?;
        let trimmed = dir.trim();
        if trimmed.is_empty() {
            return None;
        }
        let cap = std::env::var("CLARA_PROFILE_MAX_EVENTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_PROFILE_EVENTS);
        Some(Self::new(PathBuf::from(trimmed), workload_label).with_max_events(cap))
    }
}

pub(crate) fn clamp_max_events(n: usize) -> usize {
    n.clamp(MIN_PROFILE_EVENTS, MAX_PROFILE_EVENTS)
}

/// Active scoped profiling session that flushes `summary.json` and `trace.json` on completion.
pub struct ProfileSession {
    options: ProfilingOptions,
    subscriber: Arc<ClaraProfileSubscriber>,
    dispatch: Dispatch,
    _guard: Option<DefaultGuard>,
    started_at: Instant,
    start_res: ResourceSnapshot,
    flushed: bool,
}

impl ProfileSession {
    pub fn dispatch(&self) -> Dispatch {
        self.dispatch.clone()
    }

    pub fn active_span_count(&self) -> usize {
        self.subscriber.active_span_count()
    }

    pub fn dropped_events(&self) -> u64 {
        self.subscriber.dropped_events()
    }

    /// Explicitly finalizes telemetry, builds `ProfileSummary`, and writes `summary.json` + `trace.json`.
    pub fn flush_and_finish(&mut self) -> std::io::Result<ProfileSummary> {
        self.flushed = true;
        // Drop the thread-local default guard before building final summaries so post-run reads aren't traced.
        let _ = self._guard.take();
        let wall_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        let end_res = capture_resource_snapshot();
        let resource_delta = ResourceDelta::between(&self.start_res, &end_res);
        let spans = self.subscriber.snapshot_records();
        let host_tools = detect_host_profiling_tools();
        let hotspots = export::build_hotspots(&spans, wall_ms);
        let summary = ProfileSummary {
            workload: self.options.workload_label.clone(),
            wall_ms,
            captured_spans: spans.len(),
            dropped_events: self.subscriber.dropped_events(),
            max_events: self.options.max_events,
            active_spans_remaining: self.subscriber.active_span_count(),
            resource_delta,
            host_tools,
            hotspots,
        };
        write_profile_artifacts(&self.options.output_dir, &summary, &spans)?;
        Ok(summary)
    }
}

impl Drop for ProfileSession {
    fn drop(&mut self) {
        if !self.flushed {
            let _ = self.flush_and_finish();
        }
    }
}

/// Installs an opt-in scoped `tracing` subscriber for the current thread and returns its session handle.
pub fn activate_profile_session(mut options: ProfilingOptions) -> ProfileSession {
    options.max_events = clamp_max_events(options.max_events);
    let subscriber = Arc::new(ClaraProfileSubscriber::new(options.max_events, 4096));
    let dispatch = Dispatch::new(Arc::clone(&subscriber));
    let guard = dispatcher::set_default(&dispatch);
    let started_at = Instant::now();
    let start_res = capture_resource_snapshot();
    ProfileSession {
        options,
        subscriber,
        dispatch,
        _guard: Some(guard),
        started_at,
        start_res,
        flushed: false,
    }
}
