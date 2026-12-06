use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread::ThreadId;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tracing::field::{Field, Visit};
use tracing::{span, Event, Metadata, Subscriber};

const ALLOWED_STRING_KEYS: &[&str] = &[
    "stage", "backend", "mode", "priority", "status", "workload", "scope", "codec", "kind",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceSpanRecord {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub name: String,
    pub target: String,
    pub thread_id: u64,
    pub start_us: f64,
    pub wall_ms: f64,
    pub active_ms: f64,
    pub self_ms: f64,
    pub args: BTreeMap<String, String>,
}

struct ActiveSpan {
    id: u64,
    parent_id: Option<u64>,
    name: &'static str,
    target: &'static str,
    ref_count: usize,
    thread_id: u64,
    created_at: Instant,
    active_ns: u64,
    child_active_ns: u64,
    args: BTreeMap<String, String>,
}

#[derive(Default)]
struct SubscriberState {
    active: HashMap<u64, ActiveSpan>,
    enter_stacks: HashMap<ThreadId, Vec<(u64, Instant, u64)>>,
    completed: VecDeque<TraceSpanRecord>,
}

/// Scoped bounded in-process tracing subscriber filtering `clara_soul*` targets without PII.
pub struct ClaraProfileSubscriber {
    origin: Instant,
    next_id: AtomicU64,
    dropped_events: AtomicU64,
    max_events: usize,
    max_active_spans: usize,
    state: Mutex<SubscriberState>,
}

impl ClaraProfileSubscriber {
    pub fn new(max_events: usize, max_active_spans: usize) -> Self {
        Self {
            origin: Instant::now(),
            next_id: AtomicU64::new(1),
            dropped_events: AtomicU64::new(0),
            max_events: max_events.max(1),
            max_active_spans: max_active_spans.max(16),
            state: Mutex::new(SubscriberState::default()),
        }
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped_events.load(Ordering::Relaxed)
    }

    pub fn active_span_count(&self) -> usize {
        self.state.lock().map(|g| g.active.len()).unwrap_or(0)
    }

    pub fn snapshot_records(&self) -> Vec<TraceSpanRecord> {
        self.state
            .lock()
            .map(|g| g.completed.iter().cloned().collect())
            .unwrap_or_default()
    }
}

struct SafeFieldVisitor<'a> {
    out: &'a mut BTreeMap<String, String>,
}

impl Visit for SafeFieldVisitor<'_> {
    fn record_debug(&mut self, _field: &Field, _value: &dyn std::fmt::Debug) {
        // Deliberately omit arbitrary Debug values to avoid accidental prompt/PII leakage.
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        if ALLOWED_STRING_KEYS.contains(&field.name()) || is_numeric_metric_key(field.name()) {
            self.out.insert(field.name().to_string(), value.to_string());
        }
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        if ALLOWED_STRING_KEYS.contains(&field.name()) || is_numeric_metric_key(field.name()) {
            self.out.insert(field.name().to_string(), value.to_string());
        }
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.out.insert(field.name().to_string(), value.to_string());
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if ALLOWED_STRING_KEYS.contains(&field.name()) {
            let clean: String = value.chars().take(64).collect();
            self.out.insert(field.name().to_string(), clean);
        }
    }
}

fn is_numeric_metric_key(name: &str) -> bool {
    matches!(
        name,
        "samples"
            | "count"
            | "tokens"
            | "prompt_tokens"
            | "completion_tokens"
            | "claims"
            | "results"
            | "chunks"
            | "bytes"
            | "ingested"
            | "hits"
            | "turns"
    )
}

fn current_thread_num() -> u64 {
    let tid = std::thread::current().id();
    let s = format!("{tid:?}");
    s.trim_start_matches("ThreadId(")
        .trim_end_matches(')')
        .parse::<u64>()
        .unwrap_or(1)
}

impl Subscriber for ClaraProfileSubscriber {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.is_span() && metadata.target().starts_with("clara_soul")
    }

    fn new_span(&self, attrs: &span::Attributes<'_>) -> span::Id {
        let raw_id = self.next_id.fetch_add(1, Ordering::Relaxed).max(1);
        let tid = std::thread::current().id();
        let tid_num = current_thread_num();
        let mut args = BTreeMap::new();
        let mut visitor = SafeFieldVisitor { out: &mut args };
        attrs.record(&mut visitor);

        if let Ok(mut st) = self.state.lock() {
            if st.active.len() >= self.max_active_spans {
                self.dropped_events.fetch_add(1, Ordering::Relaxed);
                return span::Id::from_u64(raw_id);
            }
            let parent_id = if let Some(p) = attrs.parent() {
                Some(p.into_u64())
            } else if attrs.is_contextual() {
                st.enter_stacks
                    .get(&tid)
                    .and_then(|stack| stack.last().map(|(sid, _, _)| *sid))
            } else {
                None
            };
            st.active.insert(
                raw_id,
                ActiveSpan {
                    id: raw_id,
                    parent_id,
                    name: attrs.metadata().name(),
                    target: attrs.metadata().target(),
                    ref_count: 1,
                    thread_id: tid_num,
                    created_at: Instant::now(),
                    active_ns: 0,
                    child_active_ns: 0,
                    args,
                },
            );
        }
        span::Id::from_u64(raw_id)
    }

    fn record(&self, id: &span::Id, values: &span::Record<'_>) {
        if let Ok(mut st) = self.state.lock() {
            if let Some(active) = st.active.get_mut(&id.into_u64()) {
                let mut visitor = SafeFieldVisitor {
                    out: &mut active.args,
                };
                values.record(&mut visitor);
            }
        }
    }

    fn record_follows_from(&self, _span: &span::Id, _follows: &span::Id) {}

    fn event(&self, _event: &Event<'_>) {}

    fn enter(&self, id: &span::Id) {
        let tid = std::thread::current().id();
        let now = Instant::now();
        if let Ok(mut st) = self.state.lock() {
            if st.active.contains_key(&id.into_u64()) {
                st.enter_stacks
                    .entry(tid)
                    .or_default()
                    .push((id.into_u64(), now, 0));
            }
        }
    }

    fn exit(&self, id: &span::Id) {
        let tid = std::thread::current().id();
        let now = Instant::now();
        if let Ok(mut st) = self.state.lock() {
            let sid = id.into_u64();
            let popped = if let Some(stack) = st.enter_stacks.get_mut(&tid) {
                if stack.last().map(|e| e.0) == Some(sid) {
                    stack.pop()
                } else {
                    stack
                        .iter()
                        .rposition(|e| e.0 == sid)
                        .map(|pos| stack.remove(pos))
                }
            } else {
                None
            };
            if let Some((_, entered_at, child_ns)) = popped {
                let dur_ns = now.saturating_duration_since(entered_at).as_nanos() as u64;
                if let Some(span_entry) = st.active.get_mut(&sid) {
                    span_entry.active_ns = span_entry.active_ns.saturating_add(dur_ns);
                    span_entry.child_active_ns = span_entry.child_active_ns.saturating_add(child_ns);
                }
                if let Some(stack) = st.enter_stacks.get_mut(&tid) {
                    if let Some(parent_frame) = stack.last_mut() {
                        parent_frame.2 = parent_frame.2.saturating_add(dur_ns);
                    }
                    if stack.is_empty() {
                        st.enter_stacks.remove(&tid);
                    }
                }
            }
        }
    }

    fn clone_span(&self, id: &span::Id) -> span::Id {
        if let Ok(mut st) = self.state.lock() {
            if let Some(active) = st.active.get_mut(&id.into_u64()) {
                active.ref_count = active.ref_count.saturating_add(1);
            }
        }
        id.clone()
    }

    fn try_close(&self, id: span::Id) -> bool {
        let now = Instant::now();
        if let Ok(mut st) = self.state.lock() {
            let sid = id.into_u64();
            let should_remove = match st.active.get_mut(&sid) {
                Some(active) => {
                    active.ref_count = active.ref_count.saturating_sub(1);
                    active.ref_count == 0
                }
                None => return false,
            };
            if should_remove {
                if let Some(done) = st.active.remove(&sid) {
                    let wall_ns = now.saturating_duration_since(done.created_at).as_nanos() as u64;
                    let start_us =
                        done.created_at
                            .saturating_duration_since(self.origin)
                            .as_secs_f64()
                            * 1_000_000.0;
                    let self_ns = done.active_ns.saturating_sub(done.child_active_ns);
                    let rec = TraceSpanRecord {
                        id: done.id,
                        parent_id: done.parent_id,
                        name: done.name.to_string(),
                        target: done.target.to_string(),
                        thread_id: done.thread_id,
                        start_us,
                        wall_ms: wall_ns as f64 / 1_000_000.0,
                        active_ms: done.active_ns as f64 / 1_000_000.0,
                        self_ms: self_ns as f64 / 1_000_000.0,
                        args: done.args,
                    };
                    if st.completed.len() >= self.max_events {
                        st.completed.pop_front();
                        self.dropped_events.fetch_add(1, Ordering::Relaxed);
                    }
                    st.completed.push_back(rec);
                }
                return true;
            }
        }
        false
    }
}
