use crate::configuration::{MemoriaConfig, MemoriaDeploymentMode};
use crate::core::state::{HealthStatus, SubsystemHealth};
use crate::memory::memoria::adapter::{
    make_memoria_health, HistoricalEmotionalRecord, MemoriaBranchInfo, MemoriaDiffResult,
    MemoriaError, MemoriaHistoryStore, MemoriaMemoryRecord, MemoriaSnapshotInfo,
    MemoriaStoredReceipt, PersonalityDevelopmentRecord, RelationshipEventRecord,
    SignificantExperienceRecord,
};
use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

pub const KIND_EMOTIONAL_TRANSITION: &str = "emotional_transition";
pub const KIND_PERSONALITY_DEVELOPMENT: &str = "personality_development";
pub const KIND_RELATIONSHIP_EVENT: &str = "relationship_event";
pub const KIND_SIGNIFICANT_EXPERIENCE: &str = "significant_experience";

/// Typed REST + MCP client for `matrixorigin/memoria` (`/v1/*` and `/mcp`).
pub struct MemoriaClient {
    config: MemoriaConfig,
    http: reqwest::Client,
    simulated_offline: AtomicBool,
}

impl MemoriaClient {
    pub fn new(config: MemoriaConfig) -> Result<Self, MemoriaError> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.request_timeout_secs.max(2)))
            .build()
            .map_err(|e| MemoriaError::Unavailable(e.to_string()))?;
        Ok(Self {
            config,
            http,
            simulated_offline: AtomicBool::new(false),
        })
    }

    /// Testing helper to force/clear a Memoria service outage.
    pub fn set_simulated_offline(&self, offline: bool) {
        self.simulated_offline.store(offline, Ordering::SeqCst);
    }

    fn base_url(&self) -> String {
        self.config.base_url.trim_end_matches('/').to_string()
    }

    fn validate_persona_ns(persona_ns: &str) -> Result<(), MemoriaError> {
        if persona_ns.is_empty() || persona_ns.starts_with("grp_") {
            return Err(MemoriaError::InvalidNamespace(format!(
                "invalid Memoria persona namespace '{persona_ns}'"
            )));
        }
        Ok(())
    }

    fn headers_for(&self, persona_ns: &str) -> Result<HeaderMap, MemoriaError> {
        Self::validate_persona_ns(persona_ns)?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let uid = HeaderValue::from_str(persona_ns)
            .map_err(|e| MemoriaError::InvalidNamespace(e.to_string()))?;
        headers.insert("X-User-Id", uid);

        if let Some(env_name) = &self.config.api_key_env
            && let Ok(token) = std::env::var(env_name)
                && !token.trim().is_empty() {
                    let val = HeaderValue::from_str(&format!("Bearer {}", token.trim()))
                        .map_err(|e| MemoriaError::Unauthorized(e.to_string()))?;
                    headers.insert(AUTHORIZATION, val);
                }
        Ok(headers)
    }

    fn ensure_online(&self) -> Result<(), MemoriaError> {
        if self.simulated_offline.load(Ordering::SeqCst) {
            return Err(MemoriaError::Unavailable(
                "memoria service unreachable (offline mode active)".into(),
            ));
        }
        Ok(())
    }

    async fn post_json(
        &self,
        persona_ns: &str,
        path: &str,
        body: &Value,
    ) -> Result<Value, MemoriaError> {
        self.ensure_online()?;
        if self.config.mode == MemoriaDeploymentMode::McpSubprocess {
            return self.call_mcp_stdio_mapped(persona_ns, path, body).await;
        }
        let url = format!("{}{}", self.base_url(), path);
        let headers = self.headers_for(persona_ns)?;
        let resp = self
            .http
            .post(&url)
            .headers(headers)
            .json(body)
            .send()
            .await
            .map_err(|e| MemoriaError::Unavailable(e.to_string()))?;
        Self::decode_response(resp).await
    }

    async fn get_json(&self, persona_ns: &str, path: &str) -> Result<Value, MemoriaError> {
        self.ensure_online()?;
        if self.config.mode == MemoriaDeploymentMode::McpSubprocess {
            return self.call_mcp_stdio_mapped(persona_ns, path, &json!({})).await;
        }
        let url = format!("{}{}", self.base_url(), path);
        let headers = self.headers_for(persona_ns)?;
        let resp = self
            .http
            .get(&url)
            .headers(headers)
            .send()
            .await
            .map_err(|e| MemoriaError::Unavailable(e.to_string()))?;
        Self::decode_response(resp).await
    }

    async fn delete_json(&self, persona_ns: &str, path: &str) -> Result<Value, MemoriaError> {
        self.ensure_online()?;
        let url = format!("{}{}", self.base_url(), path);
        let headers = self.headers_for(persona_ns)?;
        let resp = self
            .http
            .delete(&url)
            .headers(headers)
            .send()
            .await
            .map_err(|e| MemoriaError::Unavailable(e.to_string()))?;
        Self::decode_response(resp).await
    }

    async fn decode_response(resp: reqwest::Response) -> Result<Value, MemoriaError> {
        let status = resp.status();
        let text = resp
            .text()
            .await
            .map_err(|e| MemoriaError::Unavailable(e.to_string()))?;
        if status.as_u16() == 401 || status.as_u16() == 403 {
            return Err(MemoriaError::Unauthorized(text));
        }
        if !status.is_success() {
            return Err(MemoriaError::HttpStatus {
                status: status.as_u16(),
                body: text,
            });
        }
        if text.trim().is_empty() {
            return Ok(json!({ "ok": true }));
        }
        Ok(serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text })))
    }

    async fn store_idempotent_raw(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        memory_type: &str,
        session_id: Option<&str>,
        observed_at: &str,
        content: &str,
        extra_metadata: HashMap<String, Value>,
    ) -> Result<MemoriaStoredReceipt, MemoriaError> {
        let payload = json!({
            "idempotency_key": idempotency_key,
            "content": content,
            "memory_type": memory_type,
            "session_id": session_id,
            "subject_id": persona_ns,
            "trust_tier": "T1",
            "initial_confidence": 0.95,
            "observed_at": observed_at,
            "source": "clara_bhava_orchestrator",
            "extra_metadata": extra_metadata,
        });
        let val = self
            .post_json(persona_ns, "/v1/memories/idempotent", &payload)
            .await?;
        let memory_id = val
            .get("memory_id")
            .or_else(|| val.get("id"))
            .and_then(|v| v.as_str())
            .unwrap_or(idempotency_key)
            .to_string();
        let deduplicated = val
            .get("deduplicated")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let branch = val
            .get("branch")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        Ok(MemoriaStoredReceipt {
            memory_id,
            deduplicated,
            branch,
        })
    }

    /// Invokes Memoria MCP over stdio (`memoria mcp`) using JSON-RPC 2.0.
    pub async fn call_mcp_stdio_tool(
        &self,
        persona_ns: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, MemoriaError> {
        Self::validate_persona_ns(persona_ns)?;
        let mut child = Command::new(&self.config.mcp_binary)
            .args(&self.config.mcp_args)
            .env("MEMORIA_USER_ID", persona_ns)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| {
                MemoriaError::Unavailable(format!(
                    "failed to spawn '{}' for MCP: {e}",
                    self.config.mcp_binary
                ))
            })?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| MemoriaError::Mcp("missing child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| MemoriaError::Mcp("missing child stdout".into()))?;

        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "clara", "version": "0.1.0"}
            }
        });
        let call_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        });
        let msg = format!("{init_req}\n{call_req}\n");
        stdin
            .write_all(msg.as_bytes())
            .await
            .map_err(|e| MemoriaError::Mcp(e.to_string()))?;
        stdin
            .shutdown()
            .await
            .map_err(|e| MemoriaError::Mcp(e.to_string()))?;

        let mut lines = BufReader::new(stdout).lines();
        let mut out = None;
        while let Ok(Some(line)) = lines.next_line().await {
            if let Ok(v) = serde_json::from_str::<Value>(&line)
                && v.get("id").and_then(|x| x.as_i64()) == Some(2) {
                    out = Some(v);
                    break;
                }
        }
        let _ = child.kill().await;
        out.ok_or_else(|| MemoriaError::Mcp("no JSON-RPC response from memoria mcp".into()))
    }

    async fn call_mcp_stdio_mapped(
        &self,
        persona_ns: &str,
        rest_path: &str,
        body: &Value,
    ) -> Result<Value, MemoriaError> {
        let (tool, args) = match rest_path {
            "/v1/memories/idempotent" | "/v1/memories" => ("memory_store", body.clone()),
            "/v1/memories/retrieve" | "/v1/memories/search" | "/v1/memories/query" => {
                ("memory_search", body.clone())
            }
            "/v1/snapshots" => ("memory_snapshot", body.clone()),
            "/v1/branches" => ("memory_branch", body.clone()),
            _ if rest_path.ends_with("/rollback") => ("memory_rollback", body.clone()),
            _ if rest_path.ends_with("/checkout") => ("memory_checkout", body.clone()),
            _ if rest_path.ends_with("/merge") => ("memory_merge", body.clone()),
            _ if rest_path.ends_with("/diff") => ("memory_diff", body.clone()),
            _ => {
                return Err(MemoriaError::Mcp(format!(
                    "endpoint '{rest_path}' requires Memoria REST mode"
                )));
            }
        };
        self.call_mcp_stdio_tool(persona_ns, tool, args).await
    }

    /// JSON-RPC 2.0 Streamable HTTP MCP call (`POST /mcp`).
    pub async fn call_mcp_http(
        &self,
        persona_ns: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, MemoriaError> {
        let rpc = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        });
        self.post_json(persona_ns, "/mcp", &rpc).await
    }
}

#[async_trait]
impl MemoriaHistoryStore for MemoriaClient {
    async fn health_check(&self, persona_ns: &str) -> SubsystemHealth {
        if let Err(e) = self.ensure_online() {
            return make_memoria_health(HealthStatus::Unavailable, persona_ns, e.to_string());
        }
        if self.config.mode == MemoriaDeploymentMode::McpSubprocess {
            let status = Command::new(&self.config.mcp_binary)
                .arg("--version")
                .output()
                .await;
            return match status {
                Ok(out) if out.status.success() => make_memoria_health(
                    HealthStatus::Healthy,
                    persona_ns,
                    format!("Memoria MCP binary '{}' reachable", self.config.mcp_binary),
                ),
                Ok(out) => make_memoria_health(
                    HealthStatus::Unavailable,
                    persona_ns,
                    format!("Memoria MCP binary exited with {}", out.status),
                ),
                Err(e) => make_memoria_health(
                    HealthStatus::Unavailable,
                    persona_ns,
                    format!("Memoria MCP binary '{}' not available: {e}", self.config.mcp_binary),
                ),
            };
        }
        let url = format!("{}/health", self.base_url());
        let Ok(headers) = self.headers_for(persona_ns) else {
            return make_memoria_health(
                HealthStatus::Unavailable,
                persona_ns,
                "invalid persona namespace",
            );
        };
        match self.http.get(&url).headers(headers).send().await {
            Ok(resp) if resp.status().is_success() => {
                let mut h = make_memoria_health(
                    HealthStatus::Healthy,
                    persona_ns,
                    format!("Connected to Memoria at {}", self.base_url()),
                );
                if let Ok(snaps) = self.list_snapshots(persona_ns).await {
                    h.latest_snapshot = snaps.first().map(|s| s.name.clone());
                }
                h
            }
            Ok(resp) => make_memoria_health(
                HealthStatus::Unavailable,
                persona_ns,
                format!("Memoria /health returned HTTP {}", resp.status()),
            ),
            Err(e) => make_memoria_health(
                HealthStatus::Unavailable,
                persona_ns,
                format!("Memoria unreachable at {}: {e}", self.base_url()),
            ),
        }
    }

    async fn store_emotional_transition(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &HistoricalEmotionalRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError> {
        let m = &record.resulting_state.mood;
        let content = format!(
            "[EmotionalTransition] mood={} intensity={:.2} classification={} trigger=\"{}\" \
             vector=(joy={:.2},arousal={:.2},dom={:.2},trust={:.2},int={:.2},frust={:.2})",
            record.mood_label,
            record.intensity,
            record.classification,
            record.triggering_event,
            m.joy,
            m.arousal,
            m.dominance,
            m.trust,
            m.interest,
            m.frustration
        );
        let mut meta = HashMap::new();
        meta.insert("kind".into(), json!(KIND_EMOTIONAL_TRANSITION));
        meta.insert("event_id".into(), json!(record.event_id.to_string()));
        meta.insert("persona_id".into(), json!(record.persona_id.to_string()));
        meta.insert("bhava_version".into(), json!(record.bhava_version));
        meta.insert("classification".into(), json!(record.classification));
        meta.insert("significance".into(), json!(record.significance));
        meta.insert("record".into(), serde_json::to_value(record)?);
        self.store_idempotent_raw(
            persona_ns,
            idempotency_key,
            "episodic",
            Some(&record.session_id),
            &record.timestamp.to_rfc3339(),
            &content,
            meta,
        )
        .await
    }

    async fn store_personality_development(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &PersonalityDevelopmentRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError> {
        let content = format!(
            "[PersonalityDevelopment] trait={} {} -> {} trigger=\"{}\"",
            record.trait_name, record.previous_level, record.new_level, record.trigger
        );
        let mut meta = HashMap::new();
        meta.insert("kind".into(), json!(KIND_PERSONALITY_DEVELOPMENT));
        meta.insert("event_id".into(), json!(record.event_id.to_string()));
        meta.insert("persona_id".into(), json!(record.persona_id.to_string()));
        meta.insert("trait_name".into(), json!(record.trait_name));
        meta.insert("record".into(), serde_json::to_value(record)?);
        self.store_idempotent_raw(
            persona_ns,
            idempotency_key,
            "profile",
            None,
            &record.timestamp.to_rfc3339(),
            &content,
            meta,
        )
        .await
    }

    async fn store_relationship_event(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &RelationshipEventRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError> {
        let content = format!(
            "[RelationshipEvent] category={} affinity={:.2} trust={:.2} interactions={} desc=\"{}\"",
            record.category,
            record.affinity,
            record.trust,
            record.interaction_count,
            record.description
        );
        let mut meta = HashMap::new();
        meta.insert("kind".into(), json!(KIND_RELATIONSHIP_EVENT));
        meta.insert("event_id".into(), json!(record.event_id.to_string()));
        meta.insert("persona_id".into(), json!(record.persona_id.to_string()));
        meta.insert("record".into(), serde_json::to_value(record)?);
        self.store_idempotent_raw(
            persona_ns,
            idempotency_key,
            "episodic",
            Some(&record.session_id),
            &record.timestamp.to_rfc3339(),
            &content,
            meta,
        )
        .await
    }

    async fn store_significant_experience(
        &self,
        persona_ns: &str,
        idempotency_key: &str,
        record: &SignificantExperienceRecord,
    ) -> Result<MemoriaStoredReceipt, MemoriaError> {
        let content = format!(
            "[SignificantExperience] title=\"{}\" category={} relevance={:.2} palace_ref={} desc=\"{}\"",
            record.title,
            record.category,
            record.emotional_relevance,
            record.palace_drawer_ref,
            record.description
        );
        let mut meta = HashMap::new();
        meta.insert("kind".into(), json!(KIND_SIGNIFICANT_EXPERIENCE));
        meta.insert("experience_id".into(), json!(record.experience_id.to_string()));
        meta.insert("persona_id".into(), json!(record.persona_id.to_string()));
        meta.insert("palace_drawer_ref".into(), json!(record.palace_drawer_ref));
        meta.insert("record".into(), serde_json::to_value(record)?);
        self.store_idempotent_raw(
            persona_ns,
            idempotency_key,
            "semantic",
            Some(&record.session_id),
            &record.timestamp.to_rfc3339(),
            &content,
            meta,
        )
        .await
    }

    async fn retrieve_memories(
        &self,
        persona_ns: &str,
        query: &str,
        top_k: usize,
    ) -> Result<Vec<MemoriaMemoryRecord>, MemoriaError> {
        let payload = json!({
            "query": query,
            "top_k": top_k.max(1) as i64,
            "subject_id": persona_ns,
            "explain": "basic",
        });
        let val = self
            .post_json(persona_ns, "/v1/memories/retrieve", &payload)
            .await?;
        Ok(parse_memory_list(&val))
    }

    async fn query_by_kind(
        &self,
        persona_ns: &str,
        kind: &str,
        limit: usize,
    ) -> Result<Vec<MemoriaMemoryRecord>, MemoriaError> {
        let payload = json!({
            "extra_metadata_filter": { "kind": kind },
            "subject_id": persona_ns,
            "limit": limit.clamp(1, 500) as i64,
        });
        let val = self
            .post_json(persona_ns, "/v1/memories/query", &payload)
            .await?;
        Ok(parse_memory_list(&val))
    }

    async fn create_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
        description: &str,
    ) -> Result<MemoriaSnapshotInfo, MemoriaError> {
        let payload = json!({
            "name": name,
            "description": description,
        });
        let val = self.post_json(persona_ns, "/v1/snapshots", &payload).await?;
        Ok(MemoriaSnapshotInfo {
            name: val
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(name)
                .to_string(),
            description: val
                .get("description")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .or_else(|| Some(description.to_string())),
            created_at: val
                .get("created_at")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            memory_count: val.get("memory_count").and_then(|v| v.as_i64()),
        })
    }

    async fn list_snapshots(
        &self,
        persona_ns: &str,
    ) -> Result<Vec<MemoriaSnapshotInfo>, MemoriaError> {
        let val = self.get_json(persona_ns, "/v1/snapshots").await?;
        let arr = val
            .as_array()
            .or_else(|| val.get("snapshots").and_then(|v| v.as_array()))
            .cloned()
            .unwrap_or_default();
        Ok(arr
            .into_iter()
            .filter_map(|item| {
                let name = item.get("name").and_then(|v| v.as_str())?.to_string();
                Some(MemoriaSnapshotInfo {
                    name,
                    description: item
                        .get("description")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    created_at: item
                        .get("created_at")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    memory_count: item.get("memory_count").and_then(|v| v.as_i64()),
                })
            })
            .collect())
    }

    async fn diff_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<MemoriaDiffResult, MemoriaError> {
        let val = self
            .get_json(persona_ns, &format!("/v1/snapshots/{name}/diff"))
            .await?;
        Ok(parse_diff(name, "HEAD", val))
    }

    async fn rollback_snapshot(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<Value, MemoriaError> {
        self.post_json(persona_ns, &format!("/v1/snapshots/{name}/rollback"), &json!({}))
            .await
    }

    async fn create_branch(
        &self,
        persona_ns: &str,
        name: &str,
        from_snapshot: Option<&str>,
    ) -> Result<MemoriaBranchInfo, MemoriaError> {
        let payload = json!({
            "name": name,
            "from_snapshot": from_snapshot,
        });
        let val = self.post_json(persona_ns, "/v1/branches", &payload).await?;
        Ok(MemoriaBranchInfo {
            name: val
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or(name)
                .to_string(),
            active: val.get("active").and_then(|v| v.as_bool()).unwrap_or(false),
            base_snapshot: from_snapshot.map(str::to_string),
            created_at: val
                .get("created_at")
                .and_then(|v| v.as_str())
                .map(str::to_string),
        })
    }

    async fn list_branches(
        &self,
        persona_ns: &str,
    ) -> Result<Vec<MemoriaBranchInfo>, MemoriaError> {
        let val = self.get_json(persona_ns, "/v1/branches").await?;
        let arr = val
            .as_array()
            .or_else(|| val.get("branches").and_then(|v| v.as_array()))
            .cloned()
            .unwrap_or_default();
        Ok(arr
            .into_iter()
            .filter_map(|item| {
                let name = item.get("name").and_then(|v| v.as_str())?.to_string();
                Some(MemoriaBranchInfo {
                    name,
                    active: item.get("active").and_then(|v| v.as_bool()).unwrap_or(false),
                    base_snapshot: item
                        .get("base_snapshot")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    created_at: item
                        .get("created_at")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                })
            })
            .collect())
    }

    async fn checkout_branch(&self, persona_ns: &str, name: &str) -> Result<(), MemoriaError> {
        self.post_json(
            persona_ns,
            &format!("/v1/branches/{name}/checkout"),
            &json!({}),
        )
        .await?;
        Ok(())
    }

    async fn diff_branch(
        &self,
        persona_ns: &str,
        name: &str,
    ) -> Result<MemoriaDiffResult, MemoriaError> {
        let val = self
            .get_json(persona_ns, &format!("/v1/branches/{name}/diff"))
            .await?;
        Ok(parse_diff("main", name, val))
    }

    async fn merge_branch(&self, persona_ns: &str, name: &str) -> Result<Value, MemoriaError> {
        self.post_json(persona_ns, &format!("/v1/branches/{name}/merge"), &json!({}))
            .await
    }

    async fn run_governance(&self, persona_ns: &str) -> Result<Value, MemoriaError> {
        self.post_json(persona_ns, "/v1/governance", &json!({}))
            .await
    }

    async fn consolidate(&self, persona_ns: &str) -> Result<Value, MemoriaError> {
        self.post_json(persona_ns, "/v1/consolidate", &json!({}))
            .await
    }

    async fn delete_persona_history(&self, persona_ns: &str) -> Result<(), MemoriaError> {
        let _ = self
            .post_json(
                persona_ns,
                "/v1/memories/purge",
                &json!({ "subject_id": persona_ns }),
            )
            .await?;
        // Clean up branches other than main if supported
        if let Ok(branches) = self.list_branches(persona_ns).await {
            for b in branches {
                if b.name != "main" {
                    let _ = self
                        .delete_json(persona_ns, &format!("/v1/branches/{}", b.name))
                        .await;
                }
            }
        }
        Ok(())
    }
}

fn parse_memory_list(val: &Value) -> Vec<MemoriaMemoryRecord> {
    let arr = val
        .as_array()
        .or_else(|| val.get("memories").and_then(|v| v.as_array()))
        .or_else(|| val.get("items").and_then(|v| v.as_array()))
        .or_else(|| val.get("results").and_then(|v| v.as_array()))
        .cloned()
        .unwrap_or_default();
    arr.into_iter()
        .filter_map(|item| {
            let memory_id = item
                .get("memory_id")
                .or_else(|| item.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let content = item.get("content").and_then(|v| v.as_str())?.to_string();
            let memory_type = item
                .get("memory_type")
                .and_then(|v| v.as_str())
                .unwrap_or("semantic")
                .to_string();
            let extra_metadata = item
                .get("extra_metadata")
                .and_then(|v| serde_json::from_value::<HashMap<String, Value>>(v.clone()).ok())
                .unwrap_or_default();
            Some(MemoriaMemoryRecord {
                memory_id,
                content,
                memory_type,
                session_id: item
                    .get("session_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                observed_at: item
                    .get("observed_at")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                source: item
                    .get("source")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                score: item.get("score").and_then(|v| v.as_f64()),
                extra_metadata,
            })
        })
        .collect()
}

fn parse_diff(base: &str, target: &str, val: Value) -> MemoriaDiffResult {
    let added = val
        .get("added")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .or_else(|| val.get("added_count").and_then(|v| v.as_u64()).map(|n| n as usize))
        .unwrap_or(0);
    let removed = val
        .get("removed")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .or_else(|| val.get("removed_count").and_then(|v| v.as_u64()).map(|n| n as usize))
        .unwrap_or(0);
    let modified = val
        .get("modified")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .or_else(|| val.get("modified_count").and_then(|v| v.as_u64()).map(|n| n as usize))
        .unwrap_or(0);
    MemoriaDiffResult {
        base: base.to_string(),
        target: target.to_string(),
        added_count: added,
        removed_count: removed,
        modified_count: modified,
        details: val,
    }
}
