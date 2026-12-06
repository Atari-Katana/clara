use std::sync::Arc;

use tokio::sync::mpsc::UnboundedSender;

use crate::adapter::{
    AdapterError, EventStreamGuard, InferencePriority, InferenceRequest, ScheduledVerificationClient,
    SoulEvent, SoulEventKind,
};
use crate::config::{PersonaSnapshot, SoulConfig};
use crate::memory::{CurrentMemory, LongTermMemory, MemoryError, StoredTurn, TurnStatus};
use crate::retrieval::RetrievalFilter;
use crate::storage::SoulStore;
use crate::verification::{CoVeVerifier, VerificationError, VerificationMode, VerificationOutcome};

use super::turn_prepare::PreparedTurnContext;
use super::{SoulCoordinator, SoulError, SoulTurnOutcome, SoulTurnRequest, TurnThroughputStats};

impl SoulCoordinator {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_inference_verify_and_persist(
        &self,
        req: SoulTurnRequest,
        cfg: SoulConfig,
        persona_snap: PersonaSnapshot,
        prepared: PreparedTurnContext,
        event_tx: Option<UnboundedSender<SoulEvent>>,
        voice_tx: Option<UnboundedSender<String>>,
        mut events: Vec<SoulEvent>,
        mut guard: EventStreamGuard,
    ) -> Result<SoulTurnOutcome, SoulError> {
        let _span =
            tracing::info_span!(target: "clara_soul::coordinator", "coordinator.execute_turn")
                .entered();
        let PreparedTurnContext {
            force_raw,
            context,
            has_doc_evidence,
            suppress_draft_deltas,
        } = prepared;

        let mode = VerificationMode::parse(&cfg.verification.mode);
        let mut streamed_text_delta = false;
        let mut saw_reasoning_meta = false;
        let mut saw_usage = false;

        let inf_req = InferenceRequest {
            request_id: req.request_id.clone(),
            priority: InferencePriority::Interactive,
            messages: context.messages.clone(),
            max_new_tokens: req.max_output_tokens,
            temperature: 0.0,
            cancellation: req.cancellation.clone(),
        };
        let inf_resp = match self.scheduler.submit_streaming(&inf_req, &mut |kind| match kind {
            SoulEventKind::TextDelta(ref delta) => {
                if !suppress_draft_deltas && !delta.is_empty() {
                    streamed_text_delta = true;
                    self.emit_event(&req, &event_tx, &mut events, &mut guard, kind);
                }
            }
            SoulEventKind::ReasoningMeta(_) => {
                saw_reasoning_meta = true;
                self.emit_event(&req, &event_tx, &mut events, &mut guard, kind);
            }
            SoulEventKind::Usage { .. } => {
                saw_usage = true;
                self.emit_event(&req, &event_tx, &mut events, &mut guard, kind);
            }
            other => {
                self.emit_event(&req, &event_tx, &mut events, &mut guard, other);
            }
        }) {
            Ok(r) => r,
            Err(AdapterError::Cancelled) => {
                self.persist_interrupted_turn(&req, &persona_snap.revision_hash, force_raw);
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::Cancelled,
                );
                return Err(SoulError::Adapter(AdapterError::Cancelled));
            }
            Err(e) => {
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::Failed(e.to_string()),
                );
                return Err(SoulError::Adapter(e));
            }
        };

        // 6. Separate reasoning channel metadata from candidate answer text.
        let throughput = TurnThroughputStats::from_response(&inf_resp);
        *self.last_turn_stats.lock().unwrap() = Some(throughput.clone());
        if !saw_reasoning_meta {
            if let Some(ref meta) = inf_resp.reasoning_meta {
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::ReasoningMeta(meta.clone()),
                );
            }
        }
        if !saw_usage {
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::Usage {
                    prompt_tokens: inf_resp.prompt_tokens,
                    completion_tokens: inf_resp.completion_tokens,
                    exact: inf_resp.exact_token_counts,
                },
            );
        }

        if mode == VerificationMode::Strict {
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::VerificationProgress("checking sources".into()),
            );
        }

        // Check cancellation before starting Step 7 CoVe.
        if req.cancellation.is_cancelled() {
            self.persist_interrupted_turn(&req, &persona_snap.revision_hash, force_raw);
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::Cancelled,
            );
            return Err(SoulError::Adapter(AdapterError::Cancelled));
        }

        // 7. Run CoVe + OperationalTruthGuard gate before presenting or voicing accepted output.
        let verify_res = {
            let store = self.store.lock().unwrap();
            let v_guard = self.vector_index.lock().unwrap();
            let filter = RetrievalFilter {
                allowed_scopes: req.allowed_scopes.clone(),
                max_candidates: cfg.memory.retrieval_candidates,
                max_results: cfg.memory.retrieval_results,
                max_per_source: 3,
            };
            let client = ScheduledVerificationClient {
                scheduler: Arc::clone(&self.scheduler),
                request_id: req.request_id.clone(),
                cancellation: req.cancellation.clone(),
            };
            let _cove_span = tracing::info_span!(
                target: "clara_soul::coordinator",
                "coordinator.cove_verify"
            )
            .entered();
            CoVeVerifier::verify_turn(
                &store,
                &*self.embedder,
                v_guard.as_ref(),
                &client,
                &cfg.verification,
                &filter,
                &req.turn_id,
                &req.request_id,
                &self.config_revision,
                &req.user_message,
                &inf_resp.text,
                has_doc_evidence,
                req.is_nvsr_fiction,
                &req.operational_evidence,
            )
        };

        // Cancellation raised during CoVe must abort before finalizing or voicing fallback text.
        if req.cancellation.is_cancelled() {
            self.persist_interrupted_turn(&req, &persona_snap.revision_hash, force_raw);
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::Cancelled,
            );
            return Err(SoulError::Adapter(AdapterError::Cancelled));
        }

        let outcome = match verify_res {
            Ok(outcome) => outcome,
            Err(VerificationError::Cancelled) => {
                self.persist_interrupted_turn(&req, &persona_snap.revision_hash, force_raw);
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::Cancelled,
                );
                return Err(SoulError::Adapter(AdapterError::Cancelled));
            }
            Err(e) => {
                let msg = e.to_string();
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::Failed(msg.clone()),
                );
                return Err(SoulError::Other(msg));
            }
        };

        // 8. Persist accepted assistant answer and drain learning outbox; isolate rejected drafts.
        if let Err(err) = self.persist_verified_turn(
            &req,
            &persona_snap.revision_hash,
            &inf_resp.text,
            &outcome,
            force_raw,
        ) {
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::Failed(err.to_string()),
            );
            return Err(err);
        }

        for claim in &outcome.report.claims {
            for r in &claim.evidence_refs {
                self.emit_event(
                    &req,
                    &event_tx,
                    &mut events,
                    &mut guard,
                    SoulEventKind::Citation(r.clone()),
                );
            }
        }
        if outcome.draft_rejected && streamed_text_delta {
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::DraftReplaced(outcome.final_answer.clone()),
            );
        } else if (outcome.draft_rejected || !streamed_text_delta)
            && !outcome.final_answer.is_empty()
        {
            self.emit_event(
                &req,
                &event_tx,
                &mut events,
                &mut guard,
                SoulEventKind::TextDelta(outcome.final_answer.clone()),
            );
        }
        self.emit_event(
            &req,
            &event_tx,
            &mut events,
            &mut guard,
            SoulEventKind::Completed,
        );

        *self.last_evidence_report.lock().unwrap() = Some(outcome.report.clone());

        // Voice output receives ONLY accepted assistant text (never reasoning metadata).
        let voice_eligible_text = if outcome.final_answer.trim().is_empty() {
            None
        } else {
            if let Some(ref vtx) = voice_tx {
                let _ = vtx.send(outcome.final_answer.clone());
            }
            Some(outcome.final_answer.clone())
        };

        Ok(SoulTurnOutcome {
            session_id: req.session_id,
            request_id: req.request_id,
            turn_id: req.turn_id,
            accepted_text: outcome.final_answer,
            voice_eligible_text,
            persona_revision: persona_snap.revision_hash,
            context_manifest: context.manifest,
            evidence_report: outcome.report,
            throughput,
            events,
            draft_rejected: outcome.draft_rejected,
            cancelled: false,
        })
    }

    fn persist_verified_turn(
        &self,
        req: &SoulTurnRequest,
        persona_revision: &str,
        raw_draft: &str,
        outcome: &VerificationOutcome,
        force_raw: bool,
    ) -> Result<(), SoulError> {
        let _persist_span = tracing::info_span!(
            target: "clara_soul::coordinator",
            "coordinator.persist_turn"
        )
        .entered();
        let mut store = self.store.lock().unwrap();
        let mut record_storage_err = |err: MemoryError| -> SoulError {
            *self.last_storage_error.lock().unwrap() = Some(err.to_string());
            SoulError::Memory(err)
        };
        let seq_num = store
            .conn()
            .query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM turns WHERE session_id = ?1",
                rusqlite::params![req.session_id],
                |r| r.get::<_, i64>(0),
            )
            .map_err(|e| record_storage_err(MemoryError::from(e)))?;

        if outcome.draft_rejected {
            let rejected_draft = StoredTurn {
                turn_id: format!("{}:draft_rejected", req.turn_id),
                session_id: req.session_id.clone(),
                request_id: req.request_id.clone(),
                seq: seq_num,
                role: "assistant_draft".into(),
                status: TurnStatus::RejectedDraft,
                persona_revision: persona_revision.to_string(),
                created_at: SoulStore::now_secs(),
                content: raw_draft.to_string(),
            };
            LongTermMemory::record_turn_with_outbox(
                &mut store,
                &rejected_draft,
                req.active_project.as_deref(),
                None,
                64,
                force_raw,
            )
            .map_err(&mut record_storage_err)?;
        }

        let accepted_seq = if outcome.draft_rejected {
            seq_num + 1
        } else {
            seq_num
        };
        let accepted_turn = StoredTurn {
            turn_id: format!("{}:a", req.turn_id),
            session_id: req.session_id.clone(),
            request_id: req.request_id.clone(),
            seq: accepted_seq,
            role: "assistant".into(),
            status: TurnStatus::AcceptedAssistant,
            persona_revision: persona_revision.to_string(),
            created_at: SoulStore::now_secs(),
            content: outcome.final_answer.clone(),
        };
        LongTermMemory::record_turn_with_outbox(
            &mut store,
            &accepted_turn,
            req.active_project.as_deref(),
            None,
            64,
            force_raw,
        )
        .map_err(&mut record_storage_err)?;
        let _ = LongTermMemory::drain_outbox(&mut store, 16).map_err(&mut record_storage_err)?;
        CurrentMemory::clear_checkpoint(&store, &req.request_id)
            .map_err(&mut record_storage_err)?;
        *self.last_storage_error.lock().unwrap() = None;
        Ok(())
    }

    /// Persists an explicit `InterruptedReply` checkpoint when a turn is cancelled before completion.
    fn persist_interrupted_turn(
        &self,
        req: &SoulTurnRequest,
        persona_revision: &str,
        force_raw: bool,
    ) {
        let mut store = self.store.lock().unwrap();
        let seq_num = match store.conn().query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM turns WHERE session_id = ?1",
            rusqlite::params![req.session_id],
            |r| r.get::<_, i64>(0),
        ) {
            Ok(seq) => seq,
            Err(err) => {
                *self.last_storage_error.lock().unwrap() = Some(err.to_string());
                return;
            }
        };
        let interrupted = StoredTurn {
            turn_id: format!("{}:a_int", req.turn_id),
            session_id: req.session_id.clone(),
            request_id: req.request_id.clone(),
            seq: seq_num,
            role: "assistant".into(),
            status: TurnStatus::InterruptedReply,
            persona_revision: persona_revision.to_string(),
            created_at: SoulStore::now_secs(),
            content: "[interrupted before reply completion]".into(),
        };
        if let Err(err) = LongTermMemory::record_turn_with_outbox(
            &mut store,
            &interrupted,
            req.active_project.as_deref(),
            None,
            64,
            force_raw,
        ) {
            *self.last_storage_error.lock().unwrap() = Some(err.to_string());
        }
    }
}
