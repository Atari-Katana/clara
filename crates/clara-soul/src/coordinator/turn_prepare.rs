use tokio::sync::mpsc::UnboundedSender;

use crate::adapter::{EventStreamGuard, SoulEvent, SoulEventKind};
use crate::beacons::BeaconStore;
use crate::config::{PersonaSnapshot, SoulConfig};
use crate::memory::{
    assemble_context, ContextBudget, ContextCandidate, ContextMemory, CurrentMemory,
    LongTermMemory, MemoryError, MemoryRecord, MemoryScope, ShortTermMemory, SourceKind,
    StoredTurn, TurnStatus,
};
use crate::retrieval::{HybridRetriever, RetrievalFilter};
use crate::storage::SoulStore;
use crate::verification::VerificationMode;

use super::{
    SoulCoordinator, SoulError, SoulTurnRequest, MAX_USER_INPUT_BYTES, TRUSTED_SYSTEM_POLICY,
};

pub(super) struct PreparedTurnContext {
    pub(super) force_raw: bool,
    pub(super) context: ContextMemory,
    pub(super) has_doc_evidence: bool,
    pub(super) suppress_draft_deltas: bool,
}

pub(super) fn validate_turn_request(req: &SoulTurnRequest) -> Result<(), SoulError> {
    // 1. Validate request size without silently discarding input.
    if req.user_message.trim().is_empty() {
        return Err(SoulError::InvalidInput("user message cannot be empty".into()));
    }
    if req.user_message.len() > MAX_USER_INPUT_BYTES {
        return Err(SoulError::InvalidInput(format!(
            "user message {} bytes exceeds limit {} bytes",
            req.user_message.len(),
            MAX_USER_INPUT_BYTES
        )));
    }
    Ok(())
}

fn should_suppress_draft_deltas(
    cfg: &SoulConfig,
    req: &SoulTurnRequest,
    has_doc_evidence: bool,
) -> bool {
    let mode = VerificationMode::parse(&cfg.verification.mode);
    let lower_user_msg = req.user_message.to_lowercase();
    let has_cove_query_trigger = lower_user_msg.contains("verify")
        || lower_user_msg.contains("cite")
        || lower_user_msg.contains("document");
    let has_operational_evidence = !req.operational_evidence.is_empty();
    let has_operational_query_trigger = lower_user_msg.contains("status")
        || lower_user_msg.contains("result")
        || lower_user_msg.contains("output")
        || lower_user_msg.contains("command")
        || lower_user_msg.contains("test")
        || lower_user_msg.contains("build")
        || lower_user_msg.contains("file")
        || lower_user_msg.contains("commit")
        || lower_user_msg.contains("did you")
        || lower_user_msg.contains("have you")
        || lower_user_msg.contains("was the")
        || lower_user_msg.contains("were the");
    mode == VerificationMode::Strict
        || (mode == VerificationMode::Adaptive
            && !req.is_nvsr_fiction
            && (has_doc_evidence
                || has_cove_query_trigger
                || has_operational_evidence
                || has_operational_query_trigger))
}

impl SoulCoordinator {
    pub(super) fn prepare_turn_context(
        &self,
        req: &SoulTurnRequest,
        cfg: &SoulConfig,
        persona_snap: &PersonaSnapshot,
        event_tx: &Option<UnboundedSender<SoulEvent>>,
        events: &mut Vec<SoulEvent>,
        guard: &mut EventStreamGuard,
    ) -> Result<PreparedTurnContext, SoulError> {
        let _span = tracing::info_span!(
            target: "clara_soul::coordinator",
            "coordinator.prepare_context"
        )
        .entered();
        let now = SoulStore::now_secs();
        let force_raw = cfg.compression.codec == "raw";
        let current = CurrentMemory::new(
            &req.session_id,
            &req.request_id,
            &req.turn_id,
            &req.user_message,
        );

        let store_res: Result<_, SoulError> = (|| {
            let mut store = self.store.lock().unwrap();
            let seq_num = store
                .conn()
                .query_row(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM turns WHERE session_id = ?1",
                    rusqlite::params![req.session_id],
                    |r| r.get::<_, i64>(0),
                )
                .map_err(|e| SoulError::Memory(MemoryError::from(e)))?;

            let user_turn = StoredTurn {
                turn_id: format!("{}:u", req.turn_id),
                session_id: req.session_id.clone(),
                request_id: req.request_id.clone(),
                seq: seq_num,
                role: "user".into(),
                status: TurnStatus::AcceptedUser,
                persona_revision: persona_snap.revision_hash.clone(),
                created_at: now,
                content: req.user_message.clone(),
            };
            let (outbox_source_kind, outbox_scope, outbox_verification_status) =
                if req.is_nvsr_fiction {
                    (
                        SourceKind::NvsrFiction,
                        MemoryScope::NvsrFiction,
                        "nvsr_fiction".to_string(),
                    )
                } else {
                    (
                        SourceKind::UserAssertion,
                        req.allowed_scopes
                            .first()
                            .cloned()
                            .unwrap_or(MemoryScope::Personal),
                        "user_stated".to_string(),
                    )
                };
            let outbox_record = MemoryRecord {
                id: format!("mem_turn_{}", req.turn_id),
                source_kind: outbox_source_kind,
                source_id: req.session_id.clone(),
                source_revision: req.turn_id.clone(),
                content_hash: MemoryRecord::compute_content_hash(&req.user_message),
                scope: outbox_scope,
                observed_at: now,
                valid_from: now,
                valid_until: None,
                verification_status: outbox_verification_status,
                superseded_by: None,
                confidence_hint: 0.8,
                visibility: "visible".into(),
                text_content: req.user_message.clone(),
                unavailable_at_source: false,
            };
            let outbox_json = serde_json::to_string(&outbox_record).unwrap_or_default();

            let mut record_storage_err = |err: MemoryError| -> SoulError {
                *self.last_storage_error.lock().unwrap() = Some(err.to_string());
                SoulError::Memory(err)
            };

            LongTermMemory::record_turn_with_outbox(
                &mut store,
                &user_turn,
                req.active_project.as_deref(),
                Some((
                    &format!("outbox:{}", req.turn_id),
                    "extract_fact",
                    &outbox_json,
                )),
                64,
                force_raw,
            )
            .map_err(&mut record_storage_err)?;
            current
                .save_checkpoint(&store)
                .map_err(&mut record_storage_err)?;

            // 3. Build bounded short-term turns strictly before current turn, hybrid retrieval, and recall beacons.
            let mut recent_turns = ShortTermMemory::page_turns(
                &store,
                &req.session_id,
                Some(seq_num),
                cfg.memory.recent_turn_limit,
            )
            .map_err(&mut record_storage_err)?;
            recent_turns
                .retain(|t| t.turn_id != user_turn.turn_id && t.request_id != req.request_id);

            let filter = RetrievalFilter {
                allowed_scopes: req.allowed_scopes.clone(),
                max_candidates: cfg.memory.retrieval_candidates,
                max_results: cfg.memory.retrieval_results,
                max_per_source: 3,
            };
            let v_guard = self.vector_index.lock().unwrap();
            let retrieval = HybridRetriever::search(
                &store,
                &*self.embedder,
                v_guard.as_ref(),
                &req.user_message,
                &filter,
            )
            .map_err(|e| SoulError::Other(e.to_string()))?;

            let beacons = if cfg.beacons.enabled {
                BeaconStore::select_beacons(
                    &store,
                    &req.user_message,
                    &req.allowed_scopes,
                    cfg.beacons.max_selected,
                    cfg.beacons.max_total_tokens,
                    cfg.beacons.max_expansion_depth,
                )
                .map_err(|e| SoulError::Other(e.to_string()))?
            } else {
                Vec::new()
            };

            Ok((recent_turns, retrieval.results, beacons))
        })();

        let (recent_turns, retrieved, beacons) = match store_res {
            Ok(v) => v,
            Err(err) => {
                self.emit_event(
                    req,
                    event_tx,
                    events,
                    guard,
                    SoulEventKind::Failed(err.to_string()),
                );
                return Err(err);
            }
        };

        let evidence_candidates: Vec<ContextCandidate> = retrieved
            .iter()
            .map(|r| ContextCandidate {
                source_id: r.source_id.clone(),
                source_revision: r.source_revision.clone(),
                layer: "long_term",
                attribution_header: format!("{} loc={}", r.source_id, r.locator),
                text: r.text.clone(),
            })
            .collect();

        // 4. Assemble exact context within active model window.
        let budget = ContextBudget {
            actual_context_window: self.scheduler.backend().context_window(),
            requested_output_reserve: req.max_output_tokens,
            template_tool_overhead: 16,
            safety_margin: 16,
        };
        let persona_prompt = if req.is_nvsr_fiction {
            format!("{} (NVSR Fiction Mode)", persona_snap.chat_prompt)
        } else {
            persona_snap.chat_prompt.clone()
        };
        let has_exact_counter = self.scheduler.backend().count_tokens("probe").is_some();
        let token_counter = |s: &str| {
            self.scheduler
                .backend()
                .count_tokens(s)
                .unwrap_or_else(|| crate::memory::estimate_tokens(s))
        };
        let context = match assemble_context(
            &budget,
            TRUSTED_SYSTEM_POLICY,
            &persona_prompt,
            &persona_snap.revision_hash,
            &self.config_revision,
            &current,
            &recent_turns,
            &beacons,
            &evidence_candidates,
            if has_exact_counter {
                Some(&token_counter as &dyn Fn(&str) -> usize)
            } else {
                None
            },
        ) {
            Ok(ctx) => ctx,
            Err(err) => {
                self.emit_event(
                    req,
                    event_tx,
                    events,
                    guard,
                    SoulEventKind::Failed(err.to_string()),
                );
                return Err(SoulError::Memory(err));
            }
        };
        *self.last_context_manifest.lock().unwrap() = Some(context.manifest.clone());

        let has_doc_evidence = retrieved.iter().any(|r| r.record_kind == "chunk");
        let suppress_draft_deltas = should_suppress_draft_deltas(cfg, req, has_doc_evidence);
        Ok(PreparedTurnContext {
            force_raw,
            context,
            has_doc_evidence,
            suppress_draft_deltas,
        })
    }
}
