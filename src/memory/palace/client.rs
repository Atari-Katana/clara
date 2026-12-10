use crate::core::state::{HealthStatus, SubsystemHealth};
use crate::memory::palace::adapter::{
    make_palace_health, PalaceDiaryEntry, PalaceDrawerRecord, PalaceError, PalaceExperienceStore,
    PalaceKnowledgeTriple, PalaceRetrievalHit,
};
use crate::memory::persona::{
    PersonaMemoryNamespace, ROOM_CONVERSATIONS, ROOM_DIARIES, ROOM_PREFERENCES,
};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use palace::embedder::{embed_document, embed_query};
use palace::knowledge_graph;
use palace::palace::Palace;
use palace::ranker;
use palace::store::{self, DrawerFilter};
use serde_json::json;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use uuid::Uuid;

/// Embedded `palace-rs 0.20.16` implementation storing each persona in an isolated
/// SQLite Palace database file (`<palace_dir>/personas/<uuid>/palace.db`) and
/// wing (`persona_<uuid>`), preserving verbatim drawers and provenance.
pub struct EmbeddedPalaceAdapter {
    embedder_disabled: AtomicBool,
    simulated_offline: AtomicBool,
}

impl EmbeddedPalaceAdapter {
    pub fn new() -> Self {
        Self {
            embedder_disabled: AtomicBool::new(false),
            simulated_offline: AtomicBool::new(false),
        }
    }

    /// Testing helper to force/clear an explicit Palace outage in integration tests.
    pub fn set_simulated_offline(&self, offline: bool) {
        self.simulated_offline.store(offline, Ordering::SeqCst);
    }

    fn check_online(&self) -> Result<(), PalaceError> {
        if self.simulated_offline.load(Ordering::SeqCst) {
            return Err(PalaceError::Unavailable(
                "palace store unavailable (offline mode active)".into(),
            ));
        }
        Ok(())
    }

    fn open_persona_palace(ns: &PersonaMemoryNamespace) -> Result<Palace, PalaceError> {
        if let Some(parent) = ns.palace_db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| PalaceError::Storage(e.to_string()))?;
        }
        let mut p = Palace::open_paths(&ns.palace_db_path, &ns.palace_identity_path)
            .map_err(|e| PalaceError::Storage(e.to_string()))?;
        p.set_ingest_label(format!("clara:{}", ns.persona_id));
        Ok(p)
    }

    fn open_shared_palace(ns: &PersonaMemoryNamespace) -> Result<Palace, PalaceError> {
        if let Some(parent) = ns.shared_user_db_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| PalaceError::Storage(e.to_string()))?;
        }
        let ident = ns
            .shared_user_db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("shared_identity.txt");
        let mut p = Palace::open_paths(&ns.shared_user_db_path, &ident)
            .map_err(|e| PalaceError::Storage(e.to_string()))?;
        p.set_ingest_label("clara:shared_user");
        Ok(p)
    }

    fn try_embed_doc(&self, content: &str) -> Option<Vec<f32>> {
        if self.embedder_disabled.load(Ordering::SeqCst) {
            return None;
        }
        match embed_document(content) {
            Ok(v) => Some(v),
            Err(_) => {
                self.embedder_disabled.store(true, Ordering::SeqCst);
                None
            }
        }
    }

    fn search_single_palace(
        &self,
        palace: &Palace,
        wing: &str,
        room_filter: Option<&str>,
        query: &str,
        limit: usize,
        is_shared: bool,
    ) -> Result<Vec<PalaceRetrievalHit>, PalaceError> {
        let mut use_hybrid = !self.embedder_disabled.load(Ordering::SeqCst);
        if use_hybrid {
            match palace.search_with_provenance(query, Some(wing), room_filter, limit) {
                Ok(results) => {
                    return Ok(results
                        .into_iter()
                        .map(|r| PalaceRetrievalHit {
                            drawer_id: r.drawer.id,
                            wing: r.drawer.wing,
                            room: r.drawer.room,
                            source_file: r.drawer.source_file,
                            verbatim_content: r.drawer.text,
                            filed_at: r.drawer.filed_at,
                            similarity: r.combined,
                            cosine: r.cosine,
                            bm25: r.bm25,
                            retrieval_mode: "palace_hybrid_vector_bm25".to_string(),
                            is_shared_user_context: is_shared,
                        })
                        .collect());
                }
                Err(_) => {
                    // Explicit fallback: embedder unavailable (e.g. offline without MiniLM ONNX).
                    self.embedder_disabled.store(true, Ordering::SeqCst);
                    use_hybrid = false;
                }
            }
        }

        let _ = use_hybrid;
        let query_vec = if self.embedder_disabled.load(Ordering::SeqCst) {
            None
        } else {
            embed_query(query).ok()
        };
        let filter = DrawerFilter {
            wing: Some(wing.to_string()),
            room: room_filter.map(str::to_string),
        };
        let hybrid = ranker::hybrid_search(
            palace.conn(),
            query,
            query_vec.as_deref(),
            &filter,
            limit,
        )
        .map_err(|e| PalaceError::Storage(e.to_string()))?;

        let mut hits: Vec<PalaceRetrievalHit> = hybrid
            .into_iter()
            .map(|r| PalaceRetrievalHit {
                drawer_id: r.drawer.id,
                wing: r.drawer.wing,
                room: r.drawer.room,
                source_file: r.drawer.source_file,
                verbatim_content: r.drawer.text,
                filed_at: r.drawer.filed_at,
                similarity: r.combined,
                cosine: r.cosine,
                bm25: r.bm25,
                retrieval_mode: "palace_bm25_offline".to_string(),
                is_shared_user_context: is_shared,
            })
            .collect();

        // If query tokens produced zero BM25 matches (e.g. semantic paraphrase offline),
        // supplement with most recent drawers from the persona's isolated wing so recency
        // still honors the palace drawer store.
        if hits.is_empty() {
            let recent = store::list_drawers(palace.conn(), &filter, limit)
                .map_err(|e| PalaceError::Storage(e.to_string()))?;
            for d in recent {
                hits.push(PalaceRetrievalHit {
                    drawer_id: d.id,
                    wing: d.wing,
                    room: d.room,
                    source_file: d.source_file,
                    verbatim_content: d.content,
                    filed_at: d.filed_at,
                    similarity: 0.05,
                    cosine: 0.0,
                    bm25: 0.0,
                    retrieval_mode: "palace_recency_fallback_offline".to_string(),
                    is_shared_user_context: is_shared,
                });
            }
        }

        Ok(hits)
    }
}

impl Default for EmbeddedPalaceAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl PalaceExperienceStore for EmbeddedPalaceAdapter {
    async fn health_check(&self, ns: &PersonaMemoryNamespace) -> SubsystemHealth {
        if let Err(e) = self.check_online() {
            return make_palace_health(HealthStatus::Unavailable, &ns.wing, e.to_string());
        }
        let ns_clone = ns.clone();
        let res = tokio::task::spawn_blocking(move || -> Result<i64, PalaceError> {
            let p = Self::open_persona_palace(&ns_clone)?;
            p.drawer_count()
                .map_err(|e| PalaceError::Storage(e.to_string()))
        })
        .await;

        match res {
            Ok(Ok(count)) => {
                let detail = if self.embedder_disabled.load(Ordering::SeqCst) {
                    format!("Palace SQLite healthy ({count} drawers; BM25 offline mode)")
                } else {
                    format!("Palace SQLite healthy ({count} drawers)")
                };
                make_palace_health(HealthStatus::Healthy, &ns.wing, detail)
            }
            Ok(Err(e)) => make_palace_health(HealthStatus::Unavailable, &ns.wing, e.to_string()),
            Err(e) => make_palace_health(HealthStatus::Unavailable, &ns.wing, e.to_string()),
        }
    }

    async fn store_conversation_turn(
        &self,
        ns: &PersonaMemoryNamespace,
        session_id: &str,
        turn_index: usize,
        user_text: &str,
        assistant_text: &str,
        importance: f64,
    ) -> Result<String, PalaceError> {
        let verbatim = format!("User: {user_text}\nAssistant: {assistant_text}");
        let source_file = format!("session:{session_id}");
        self.store_memory_drawer(
            ns,
            ROOM_CONVERSATIONS,
            &source_file,
            turn_index,
            &verbatim,
            importance,
        )
        .await
    }

    async fn store_memory_drawer(
        &self,
        ns: &PersonaMemoryNamespace,
        room: &str,
        source_file: &str,
        chunk_index: usize,
        content: &str,
        importance: f64,
    ) -> Result<String, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let room_s = room.to_string();
        let src_s = source_file.to_string();
        let content_s = content.to_string();
        let emb = self.try_embed_doc(&content_s);

        tokio::task::spawn_blocking(move || -> Result<String, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let path_s = ns_c.palace_db_path.display().to_string();
            let _ = store::upsert_wing(
                p.conn(),
                &ns_c.wing,
                "persona",
                "Isolated Clara persona memory wing",
                Some(&path_s),
            );
            let (_inserted, drawer_id) = store::add_drawer(
                p.conn(),
                &ns_c.wing,
                &room_s,
                &content_s,
                emb.as_deref(),
                &src_s,
                chunk_index,
                &format!("persona:{}", ns_c.persona_id),
                importance,
            )
            .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(drawer_id)
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn store_shared_user_fact(
        &self,
        ns: &PersonaMemoryNamespace,
        source_file: &str,
        content: &str,
        importance: f64,
    ) -> Result<String, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let src_s = source_file.to_string();
        let content_s = content.to_string();
        let emb = self.try_embed_doc(&content_s);

        tokio::task::spawn_blocking(move || -> Result<String, PalaceError> {
            let p = Self::open_shared_palace(&ns_c)?;
            let chunk_idx = (Utc::now().timestamp_millis() & 0xFFFF_FFFF) as usize;
            let (_inserted, drawer_id) = store::add_drawer(
                p.conn(),
                "shared_user",
                ROOM_PREFERENCES,
                &content_s,
                emb.as_deref(),
                &src_s,
                chunk_idx,
                "shared_user_policy",
                importance,
            )
            .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(drawer_id)
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn write_session_diary(
        &self,
        ns: &PersonaMemoryNamespace,
        session_id: &str,
        topic: &str,
        entry: &str,
        timestamp: DateTime<Utc>,
    ) -> Result<String, PalaceError> {
        self.check_online()?;
        let ts = timestamp.to_rfc3339();
        let full = format!("[Diary | session={session_id} | topic={topic} | {ts}]\n{entry}");
        let source_file = format!("diary:{session_id}:{}", timestamp.timestamp_millis());
        self.store_memory_drawer(ns, ROOM_DIARIES, &source_file, 0, &full, 4.0)
            .await
    }

    async fn read_diaries(
        &self,
        ns: &PersonaMemoryNamespace,
        limit: usize,
    ) -> Result<Vec<PalaceDiaryEntry>, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        tokio::task::spawn_blocking(move || -> Result<Vec<PalaceDiaryEntry>, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let filter = DrawerFilter {
                wing: Some(ns_c.wing.clone()),
                room: Some(ROOM_DIARIES.to_string()),
            };
            let drawers = store::list_drawers(p.conn(), &filter, limit)
                .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(drawers
                .into_iter()
                .map(|d| PalaceDiaryEntry {
                    drawer_id: d.id,
                    session_id: d.source_file,
                    topic: "session_diary".to_string(),
                    content: d.content,
                    filed_at: d.filed_at,
                })
                .collect())
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn add_knowledge_triple(
        &self,
        ns: &PersonaMemoryNamespace,
        subject: &str,
        predicate: &str,
        object: &str,
        confidence: f64,
        source_drawer_id: Option<&str>,
    ) -> Result<(), PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let sub = subject.to_string();
        let pred = predicate.to_string();
        let obj = object.to_string();
        let src_closet = source_drawer_id.map(str::to_string);
        tokio::task::spawn_blocking(move || -> Result<(), PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let now_date = Utc::now().format("%Y-%m-%d").to_string();
            knowledge_graph::add_triple(
                p.conn(),
                &sub,
                &pred,
                &obj,
                Some(&now_date),
                None,
                confidence.clamp(0.0, 1.0),
                src_closet.as_deref(),
                None,
            )
            .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(())
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn query_knowledge_graph(
        &self,
        ns: &PersonaMemoryNamespace,
        entity: &str,
    ) -> Result<Vec<PalaceKnowledgeTriple>, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let ent = entity.to_string();
        tokio::task::spawn_blocking(move || -> Result<Vec<PalaceKnowledgeTriple>, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let triples = p
                .kg_query(&ent)
                .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(triples
                .into_iter()
                .map(|t| PalaceKnowledgeTriple {
                    direction: t.direction,
                    subject: t.subject,
                    predicate: t.predicate,
                    object: t.object,
                    valid_from: t.valid_from,
                    valid_to: t.valid_to,
                    confidence: t.confidence,
                    current: t.current,
                })
                .collect())
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn retrieve_memories(
        &self,
        ns: &PersonaMemoryNamespace,
        query: &str,
        room_filter: Option<&str>,
        limit: usize,
        include_shared_user: bool,
    ) -> Result<Vec<PalaceRetrievalHit>, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let q = query.to_string();
        let room = room_filter.map(str::to_string);
        let embed_off = self.embedder_disabled.load(Ordering::SeqCst);

        // Execute using self-contained blocking logic matching search_single_palace
        let (mut hits, now_disabled) = tokio::task::spawn_blocking(
            move || -> Result<(Vec<PalaceRetrievalHit>, bool), PalaceError> {
                let p = Self::open_persona_palace(&ns_c)?;
                let helper = EmbeddedPalaceAdapter {
                    embedder_disabled: AtomicBool::new(embed_off),
                    simulated_offline: AtomicBool::new(false),
                };
                let mut results = helper.search_single_palace(
                    &p,
                    &ns_c.wing,
                    room.as_deref(),
                    &q,
                    limit,
                    false,
                )?;
                if include_shared_user && ns_c.shared_user_db_path.exists()
                    && let Ok(shared) = Self::open_shared_palace(&ns_c)
                        && let Ok(mut shared_hits) = helper.search_single_palace(
                            &shared,
                            "shared_user",
                            None,
                            &q,
                            (limit / 2).max(1),
                            true,
                        ) {
                            results.append(&mut shared_hits);
                        }
                Ok((results, helper.embedder_disabled.load(Ordering::SeqCst)))
            },
        )
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))??;

        if now_disabled {
            self.embedder_disabled.store(true, Ordering::SeqCst);
        }
        hits.sort_by(|a, b| {
            b.similarity
                .partial_cmp(&a.similarity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        Ok(hits)
    }

    async fn list_drawers(
        &self,
        ns: &PersonaMemoryNamespace,
        room_filter: Option<&str>,
        limit: usize,
    ) -> Result<Vec<PalaceDrawerRecord>, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let room = room_filter.map(str::to_string);
        tokio::task::spawn_blocking(move || -> Result<Vec<PalaceDrawerRecord>, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let filter = DrawerFilter {
                wing: Some(ns_c.wing.clone()),
                room,
            };
            let drawers = store::list_drawers(p.conn(), &filter, limit)
                .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(drawers
                .into_iter()
                .map(|d| PalaceDrawerRecord {
                    id: d.id,
                    wing: d.wing,
                    room: d.room,
                    content: d.content,
                    source_file: d.source_file,
                    added_by: d.added_by,
                    filed_at: d.filed_at,
                    importance: d.importance,
                })
                .collect())
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn get_drawer_by_id(
        &self,
        ns: &PersonaMemoryNamespace,
        drawer_id: &str,
    ) -> Result<Option<PalaceDrawerRecord>, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        let did = drawer_id.to_string();
        tokio::task::spawn_blocking(move || -> Result<Option<PalaceDrawerRecord>, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            let drawer = store::get_drawer(p.conn(), &did)
                .map_err(|e| PalaceError::Storage(e.to_string()))?;
            Ok(drawer.map(|d| PalaceDrawerRecord {
                id: d.id,
                wing: d.wing,
                room: d.room,
                content: d.content,
                source_file: d.source_file,
                added_by: d.added_by,
                filed_at: d.filed_at,
                importance: d.importance,
            }))
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn count_drawers(&self, ns: &PersonaMemoryNamespace) -> Result<i64, PalaceError> {
        self.check_online()?;
        let ns_c = ns.clone();
        tokio::task::spawn_blocking(move || -> Result<i64, PalaceError> {
            let p = Self::open_persona_palace(&ns_c)?;
            p.drawer_count()
                .map_err(|e| PalaceError::Storage(e.to_string()))
        })
        .await
        .map_err(|e| PalaceError::Storage(e.to_string()))?
    }

    async fn delete_persona_namespace(
        &self,
        _persona_id: Uuid,
        ns: &PersonaMemoryNamespace,
    ) -> Result<(), PalaceError> {
        if let Some(dir) = ns.palace_db_path.parent()
            && dir.exists() {
                std::fs::remove_dir_all(dir).map_err(|e| PalaceError::Storage(e.to_string()))?;
            }
        Ok(())
    }
}

/// Real stdio JSON-RPC 2.0 MCP client for invoking an external `palace mcp` server
/// process when `PalaceMode::McpSubprocess` is configured.
pub struct McpPalaceClient {
    binary: String,
}

impl McpPalaceClient {
    pub fn new(binary: impl Into<String>) -> Self {
        Self {
            binary: binary.into(),
        }
    }

    pub async fn call_tool(
        &self,
        db_path: &Path,
        tool_name: &str,
        arguments: serde_json::Value,
    ) -> Result<serde_json::Value, PalaceError> {
        let mut child = Command::new(&self.binary)
            .arg("mcp")
            .env("PALACE_DB_PATH", db_path)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .map_err(|e| PalaceError::Mcp(format!("failed to spawn {}: {e}", self.binary)))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| PalaceError::Mcp("missing child stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| PalaceError::Mcp("missing child stdout".into()))?;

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
        let payload = format!("{init_req}\n{call_req}\n");
        stdin
            .write_all(payload.as_bytes())
            .await
            .map_err(|e| PalaceError::Mcp(e.to_string()))?;
        stdin.shutdown().await.map_err(|e| PalaceError::Mcp(e.to_string()))?;

        let mut lines = BufReader::new(stdout).lines();
        let mut tool_response = None;
        while let Ok(Some(line)) = lines.next_line().await {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&line)
                && val.get("id").and_then(|v| v.as_i64()) == Some(2) {
                    tool_response = Some(val);
                    break;
                }
        }
        let _ = child.kill().await;
        tool_response.ok_or_else(|| PalaceError::Mcp("no JSON-RPC response from palace mcp".into()))
    }
}
