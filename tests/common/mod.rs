#![allow(dead_code)]

use axum::{
    extract::{Path as AxumPath, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures::stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tokio::net::TcpListener;
use uuid::Uuid;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StoredMemoriaItem {
    pub memory_id: String,
    pub content: String,
    pub memory_type: String,
    pub session_id: Option<String>,
    pub observed_at: Option<String>,
    pub source: Option<String>,
    pub branch: String,
    pub extra_metadata: HashMap<String, Value>,
}

#[derive(Default)]
pub struct MemoriaUserStore {
    pub memories: Vec<StoredMemoriaItem>,
    pub idempotency: HashMap<String, String>,
    pub snapshots: HashMap<String, Vec<StoredMemoriaItem>>,
    pub branches: HashMap<String, Vec<StoredMemoriaItem>>,
    pub active_branch: String,
}

impl MemoriaUserStore {
    fn new() -> Self {
        let mut branches = HashMap::new();
        branches.insert("main".to_string(), Vec::new());
        Self {
            memories: Vec::new(),
            idempotency: HashMap::new(),
            snapshots: HashMap::new(),
            branches,
            active_branch: "main".to_string(),
        }
    }
}

#[derive(Clone)]
pub struct TestMemoriaState {
    pub users: Arc<Mutex<HashMap<String, MemoriaUserStore>>>,
    pub offline: Arc<AtomicBool>,
}

impl TestMemoriaState {
    pub fn new() -> Self {
        Self {
            users: Arc::new(Mutex::new(HashMap::new())),
            offline: Arc::new(AtomicBool::new(false)),
        }
    }
}

pub struct TestMemoriaServer {
    pub base_url: String,
    pub state: TestMemoriaState,
    _handle: tokio::task::JoinHandle<()>,
}

impl TestMemoriaServer {
    pub async fn start() -> Self {
        let state = TestMemoriaState::new();
        let app = Router::new()
            .route("/health", get(mem_health))
            .route("/v1/memories/idempotent", post(mem_store_idempotent))
            .route("/v1/memories/retrieve", post(mem_retrieve))
            .route("/v1/memories/query", post(mem_query))
            .route("/v1/memories/purge", post(mem_purge))
            .route("/v1/snapshots", post(mem_create_snapshot).get(mem_list_snapshots))
            .route("/v1/snapshots/{name}/diff", get(mem_diff_snapshot))
            .route("/v1/snapshots/{name}/rollback", post(mem_rollback_snapshot))
            .route("/v1/branches", post(mem_create_branch).get(mem_list_branches))
            .route("/v1/branches/{name}/checkout", post(mem_checkout_branch))
            .route("/v1/branches/{name}/diff", get(mem_diff_branch))
            .route("/v1/branches/{name}/merge", post(mem_merge_branch))
            .route("/v1/branches/{name}", delete(mem_delete_branch))
            .route("/v1/governance", post(mem_governance))
            .route("/v1/consolidate", post(mem_consolidate))
            .route("/mcp", post(mem_mcp_handler))
            .with_state(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        Self {
            base_url: format!("http://{addr}"),
            state,
            _handle: handle,
        }
    }

    pub fn set_offline(&self, off: bool) {
        self.state.offline.store(off, Ordering::SeqCst);
    }

    pub fn memory_count_for(&self, user_id: &str) -> usize {
        self.state
            .users
            .lock()
            .unwrap()
            .get(user_id)
            .map(|u| u.memories.len())
            .unwrap_or(0)
    }
}

fn user_id_from(headers: &HeaderMap) -> Result<String, Response> {
    let uid = headers
        .get("X-User-Id")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("default_user")
        .to_string();
    if uid.starts_with("grp_") {
        return Err((StatusCode::FORBIDDEN, "grp_ prefix reserved").into_response());
    }
    Ok(uid)
}

fn check_online(state: &TestMemoriaState) -> Result<(), Response> {
    if state.offline.load(Ordering::SeqCst) {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "simulated memoria outage").into_response());
    }
    Ok(())
}

async fn mem_health(State(st): State<TestMemoriaState>) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    (StatusCode::OK, "ok").into_response()
}

async fn mem_store_idempotent(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = match user_id_from(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    let mut users = st.users.lock().unwrap();
    let store = users.entry(uid).or_insert_with(MemoriaUserStore::new);

    let idem_key = body
        .get("idempotency_key")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    if let Some(existing_id) = store.idempotency.get(&idem_key) {
        return Json(json!({
            "memory_id": existing_id,
            "deduplicated": true,
            "branch": store.active_branch,
        }))
        .into_response();
    }

    let memory_id = format!("mem_{}", Uuid::new_v4().simple());
    let extra = body
        .get("extra_metadata")
        .and_then(|v| serde_json::from_value::<HashMap<String, Value>>(v.clone()).ok())
        .unwrap_or_default();
    let item = StoredMemoriaItem {
        memory_id: memory_id.clone(),
        content: body
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        memory_type: body
            .get("memory_type")
            .and_then(|v| v.as_str())
            .unwrap_or("semantic")
            .to_string(),
        session_id: body
            .get("session_id")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        observed_at: body
            .get("observed_at")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        source: body
            .get("source")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        branch: store.active_branch.clone(),
        extra_metadata: extra,
    };
    store.memories.push(item.clone());
    let active_b = store.active_branch.clone();
    store.branches.entry(active_b).or_default().push(item);
    store.idempotency.insert(idem_key, memory_id.clone());

    Json(json!({
        "memory_id": memory_id,
        "deduplicated": false,
        "branch": store.active_branch,
    }))
    .into_response()
}

async fn mem_retrieve(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = match user_id_from(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    let query = body
        .get("query")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    let top_k = body.get("top_k").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
    let users = st.users.lock().unwrap();
    let Some(store) = users.get(&uid) else {
        return Json(json!({ "memories": [] })).into_response();
    };
    let mut scored: Vec<(f64, &StoredMemoriaItem)> = store
        .memories
        .iter()
        .map(|m| {
            let score = if query.is_empty() || m.content.to_lowercase().contains(&query) {
                0.95
            } else {
                let words = query.split_whitespace().collect::<Vec<_>>();
                let hits = words
                    .iter()
                    .filter(|w| m.content.to_lowercase().contains(*w))
                    .count();
                hits as f64 / words.len().max(1) as f64
            };
            (score, m)
        })
        .collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let memories: Vec<Value> = scored
        .into_iter()
        .take(top_k)
        .map(|(sc, m)| {
            json!({
                "memory_id": m.memory_id,
                "content": m.content,
                "memory_type": m.memory_type,
                "session_id": m.session_id,
                "observed_at": m.observed_at,
                "source": m.source,
                "score": sc,
                "extra_metadata": m.extra_metadata,
            })
        })
        .collect();
    Json(json!({ "memories": memories })).into_response()
}

async fn mem_query(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = match user_id_from(&headers) {
        Ok(u) => u,
        Err(r) => return r,
    };
    let limit = body.get("limit").and_then(|v| v.as_u64()).unwrap_or(100) as usize;
    let filter = body
        .get("extra_metadata_filter")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let users = st.users.lock().unwrap();
    let Some(store) = users.get(&uid) else {
        return Json(json!({ "memories": [] })).into_response();
    };
    let memories: Vec<Value> = store
        .memories
        .iter()
        .filter(|m| {
            filter
                .iter()
                .all(|(k, v)| m.extra_metadata.get(k) == Some(v))
        })
        .take(limit)
        .map(|m| {
            json!({
                "memory_id": m.memory_id,
                "content": m.content,
                "memory_type": m.memory_type,
                "session_id": m.session_id,
                "observed_at": m.observed_at,
                "source": m.source,
                "extra_metadata": m.extra_metadata,
            })
        })
        .collect();
    Json(json!({ "memories": memories })).into_response()
}

async fn mem_purge(State(st): State<TestMemoriaState>, headers: HeaderMap) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    if let Ok(uid) = user_id_from(&headers) {
        let mut users = st.users.lock().unwrap();
        users.remove(&uid);
    }
    Json(json!({ "purged": true })).into_response()
}

async fn mem_create_snapshot(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("snap")
        .to_string();
    let desc = body
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let mut users = st.users.lock().unwrap();
    let store = users.entry(uid).or_insert_with(MemoriaUserStore::new);
    let count = store.memories.len() as i64;
    store.snapshots.insert(name.clone(), store.memories.clone());
    Json(json!({
        "name": name,
        "description": desc,
        "created_at": chrono::Utc::now().to_rfc3339(),
        "memory_count": count,
    }))
    .into_response()
}

async fn mem_list_snapshots(State(st): State<TestMemoriaState>, headers: HeaderMap) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let users = st.users.lock().unwrap();
    let snaps: Vec<Value> = users
        .get(&uid)
        .map(|s| {
            s.snapshots
                .iter()
                .map(|(n, v)| json!({ "name": n, "memory_count": v.len() }))
                .collect()
        })
        .unwrap_or_default();
    Json(json!({ "snapshots": snaps })).into_response()
}

async fn mem_diff_snapshot(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let users = st.users.lock().unwrap();
    let Some(store) = users.get(&uid) else {
        return (StatusCode::NOT_FOUND, "no user").into_response();
    };
    let Some(snap) = store.snapshots.get(&name) else {
        return (StatusCode::NOT_FOUND, "snapshot not found").into_response();
    };
    let added: Vec<String> = store
        .memories
        .iter()
        .filter(|m| !snap.iter().any(|s| s.memory_id == m.memory_id))
        .map(|m| m.memory_id.clone())
        .collect();
    let removed: Vec<String> = snap
        .iter()
        .filter(|s| !store.memories.iter().any(|m| m.memory_id == s.memory_id))
        .map(|s| s.memory_id.clone())
        .collect();
    Json(json!({
        "added": added,
        "removed": removed,
        "modified": [],
    }))
    .into_response()
}

async fn mem_rollback_snapshot(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let mut users = st.users.lock().unwrap();
    let Some(store) = users.get_mut(&uid) else {
        return (StatusCode::NOT_FOUND, "no user").into_response();
    };
    let Some(snap) = store.snapshots.get(&name).cloned() else {
        return (StatusCode::NOT_FOUND, "snapshot not found").into_response();
    };
    store.memories = snap;
    Json(json!({ "rolled_back_to": name })).into_response()
}

async fn mem_create_branch(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("exp")
        .to_string();
    let mut users = st.users.lock().unwrap();
    let store = users.entry(uid).or_insert_with(MemoriaUserStore::new);
    let base = store.memories.clone();
    store.branches.insert(name.clone(), base);
    Json(json!({
        "name": name,
        "active": false,
        "created_at": chrono::Utc::now().to_rfc3339(),
    }))
    .into_response()
}

async fn mem_list_branches(State(st): State<TestMemoriaState>, headers: HeaderMap) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let users = st.users.lock().unwrap();
    let branches: Vec<Value> = users
        .get(&uid)
        .map(|s| {
            s.branches
                .keys()
                .map(|b| json!({ "name": b, "active": *b == s.active_branch }))
                .collect()
        })
        .unwrap_or_default();
    Json(json!({ "branches": branches })).into_response()
}

async fn mem_checkout_branch(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let mut users = st.users.lock().unwrap();
    let store = users.entry(uid).or_insert_with(MemoriaUserStore::new);
    if let Some(items) = store.branches.get(&name).cloned() {
        store.active_branch = name.clone();
        store.memories = items;
        Json(json!({ "checked_out": name })).into_response()
    } else {
        (StatusCode::NOT_FOUND, "branch not found").into_response()
    }
}

async fn mem_diff_branch(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let users = st.users.lock().unwrap();
    let Some(store) = users.get(&uid) else {
        return (StatusCode::NOT_FOUND, "no user").into_response();
    };
    let main_items = store.branches.get("main").cloned().unwrap_or_default();
    let target_items = store.branches.get(&name).cloned().unwrap_or_default();
    let added: Vec<String> = target_items
        .iter()
        .filter(|m| !main_items.iter().any(|x| x.memory_id == m.memory_id))
        .map(|m| m.memory_id.clone())
        .collect();
    Json(json!({ "added": added, "removed": [], "modified": [] })).into_response()
}

async fn mem_merge_branch(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let mut users = st.users.lock().unwrap();
    let Some(store) = users.get_mut(&uid) else {
        return (StatusCode::NOT_FOUND, "no user").into_response();
    };
    let branch_items = store.branches.get(&name).cloned().unwrap_or_default();
    let main_items = store.branches.entry("main".to_string()).or_default();
    for item in branch_items {
        if !main_items.iter().any(|x| x.memory_id == item.memory_id) {
            main_items.push(item);
        }
    }
    if store.active_branch == "main" {
        store.memories = main_items.clone();
    }
    Json(json!({ "merged": name })).into_response()
}

async fn mem_delete_branch(
    State(st): State<TestMemoriaState>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let uid = user_id_from(&headers).unwrap();
    let mut users = st.users.lock().unwrap();
    if let Some(store) = users.get_mut(&uid) {
        store.branches.remove(&name);
    }
    Json(json!({ "deleted": name })).into_response()
}

async fn mem_governance(State(st): State<TestMemoriaState>) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    Json(json!({ "quarantined": 0, "status": "checked" })).into_response()
}

async fn mem_consolidate(State(st): State<TestMemoriaState>) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    Json(json!({ "contradictions_detected": 0 })).into_response()
}

async fn mem_mcp_handler(State(st): State<TestMemoriaState>, Json(body): Json<Value>) -> Response {
    if let Err(r) = check_online(&st) {
        return r;
    }
    let id = body.get("id").cloned().unwrap_or(json!(1));
    let tool = body
        .get("params")
        .and_then(|p| p.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    Json(json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{ "type": "text", "text": format!("executed mcp tool {tool}") }]
        }
    }))
    .into_response()
}

// ---------------------------------------------------------------------------
// OpenAI-compatible Local LLM Test Server (SSE Streaming + Non-Streaming)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct TestLlmServerState {
    pub captured_requests: Arc<Mutex<Vec<Value>>>,
}

pub struct TestLlmServer {
    pub base_url: String,
    pub state: TestLlmServerState,
    _handle: tokio::task::JoinHandle<()>,
}

impl TestLlmServer {
    pub async fn start() -> Self {
        let state = TestLlmServerState {
            captured_requests: Arc::new(Mutex::new(Vec::new())),
        };
        let app = Router::new()
            .route("/v1/models", get(llm_models))
            .route("/v1/chat/completions", post(llm_chat))
            .with_state(state.clone());

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        Self {
            base_url: format!("http://{addr}/v1"),
            state,
            _handle: handle,
        }
    }

    pub fn last_system_prompt(&self) -> Option<String> {
        let reqs = self.state.captured_requests.lock().unwrap();
        let last = reqs.last()?;
        last.get("messages")?
            .as_array()?
            .iter()
            .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
            .and_then(|m| m.get("content").and_then(|c| c.as_str()))
            .map(str::to_string)
    }
}

async fn llm_models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{ "id": "test-local-model", "object": "model" }]
    }))
}

async fn llm_chat(
    State(st): State<TestLlmServerState>,
    Json(body): Json<Value>,
) -> Response {
    st.captured_requests.lock().unwrap().push(body.clone());
    let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let system_msg = body
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|a| a.first())
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("");
    let user_msg = body
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|a| a.last())
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("");

    let mood_tag = if system_msg.contains("Current Mood:") {
        system_msg
            .lines()
            .find(|l| l.contains("Current Mood:"))
            .unwrap_or("Mood:Unknown")
    } else {
        "Mood:Missing"
    };
    let reply = format!("Acknowledged '{user_msg}' with [{mood_tag}].");

    if stream_mode {
        let chunk1 = json!({
            "choices": [{ "delta": { "content": format!("Acknowledged '{user_msg}' ") }, "finish_reason": null }]
        });
        let chunk2 = json!({
            "choices": [{ "delta": { "content": format!("with [{mood_tag}].") }, "finish_reason": "stop" }]
        });
        let events = vec![
            Ok::<Event, Infallible>(Event::default().data(chunk1.to_string())),
            Ok::<Event, Infallible>(Event::default().data(chunk2.to_string())),
            Ok::<Event, Infallible>(Event::default().data("[DONE]")),
        ];
        Sse::new(stream::iter(events))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        Json(json!({
            "choices": [{
                "message": { "role": "assistant", "content": reply },
                "finish_reason": "stop"
            }]
        }))
        .into_response()
    }
}
