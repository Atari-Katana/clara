use std::time::Instant;

use crate::config::VerificationSettings;
use crate::embeddings::EmbeddingProvider;
use crate::retrieval::{RetrievalFilter, VectorIndex};
use crate::storage::SoulStore;

use super::claim_check::check_single_claim;
use super::operational_parser::{contains_operational_claim, parse_operational_claims};
use super::operational_types::{OperationalEvidence, OperationalTense, OperationalTruthGuard, ParsedOperationalClaim};
use super::report::{
    build_honest_fallback, persist_report, post_revision_claims_supported, run_non_full_cove_path,
};
use super::{
    ClaimCheckResult, ClaimVerdict, EvidenceReport, ExtractedClaim, VerificationError,
    VerificationMode, VerificationModelClient, VerificationOutcome,
};

pub struct CoVeVerifier;

impl CoVeVerifier {
    /// Decides whether full CoVe runs for this turn under `mode`.
    pub fn should_run_full_cove(
        mode: VerificationMode,
        has_doc_evidence: bool,
        user_query: &str,
        candidate_answer: &str,
        is_nvsr_fiction: bool,
    ) -> bool {
        if is_nvsr_fiction && mode != VerificationMode::Strict {
            return false;
        }
        match mode {
            VerificationMode::Strict => true,
            VerificationMode::Basic => false,
            VerificationMode::Adaptive => {
                has_doc_evidence
                    || contains_operational_claim(candidate_answer)
                    || candidate_answer.contains("[source:")
                    || user_query.to_lowercase().contains("verify")
                    || user_query.to_lowercase().contains("cite")
                    || user_query.to_lowercase().contains("document")
            }
        }
    }

    /// Executes the bounded 8-step Chain-of-Verification gate.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_turn(
        store: &SoulStore,
        embedder: &dyn EmbeddingProvider,
        vector_index: Option<&VectorIndex>,
        model_client: &dyn VerificationModelClient,
        settings: &VerificationSettings,
        retrieval_filter: &RetrievalFilter,
        turn_id: &str,
        request_id: &str,
        config_revision: &str,
        user_query: &str,
        candidate_answer: &str,
        has_doc_evidence: bool,
        is_nvsr_fiction: bool,
        operational_evidence: &[OperationalEvidence],
    ) -> Result<VerificationOutcome, VerificationError> {
        let _span = tracing::info_span!(
            target: "clara_soul::verification",
            "verification.cove_turn",
            has_doc_evidence = has_doc_evidence
        )
        .entered();
        let t0 = Instant::now();
        let mode = VerificationMode::parse(&settings.mode);
        let deadline = std::time::Duration::from_secs(settings.deadline_seconds.max(1));

        // Ordinary conversation or clearly scoped NVSR fiction skips expensive CoVe in Adaptive mode,
        // and never receives a "verified" badge.
        if !Self::should_run_full_cove(
            mode,
            has_doc_evidence,
            user_query,
            candidate_answer,
            is_nvsr_fiction,
        ) {
            return run_non_full_cove_path(
                store,
                mode,
                turn_id,
                request_id,
                candidate_answer,
                is_nvsr_fiction,
                operational_evidence,
                t0,
            );
        }

        // Step 2: Extract structured checkable claims (bounded JSON parsing).
        let mut model_calls_used = 1usize;
        let mut limitations = Vec::new();
        let mut claims = match model_client.extract_claims(candidate_answer) {
            Ok(c) => c,
            Err(err) => {
                if err.to_ascii_lowercase().contains("cancelled") {
                    return Err(VerificationError::Cancelled);
                }
                limitations.push(format!("claim extraction parse error: {err}"));
                let report = EvidenceReport {
                    turn_id: turn_id.to_string(),
                    mode,
                    overall_status: "insufficient_evidence".to_string(),
                    coverage_complete: false,
                    claims: Vec::new(),
                    model_calls_used,
                    repair_attempts_used: 0,
                    elapsed_ms: t0.elapsed().as_millis() as u64,
                    limitations,
                };
                persist_report(store, turn_id, &report)?;
                return Ok(VerificationOutcome {
                    final_answer: "Verification could not parse structured claims from the draft; withholding unverified claims.".to_string(),
                    draft_rejected: true,
                    report,
                });
            }
        };

        append_uncovered_operational_claims(candidate_answer, &mut claims);

        let mut coverage_complete = true;
        let total_claims_len = claims.len();
        let mut checked_claims = Vec::with_capacity(claims.len());
        let mut truncated_claims = Vec::new();
        let mut semantic_kept = 0usize;
        for claim in claims {
            if claim.operational_target.is_some() {
                // Deterministic operational checks cost zero model calls and must never be truncated.
                checked_claims.push(claim);
            } else if semantic_kept < settings.max_claims {
                semantic_kept += 1;
                checked_claims.push(claim);
            } else {
                truncated_claims.push(claim);
            }
        }
        if !truncated_claims.is_empty() {
            coverage_complete = false;
            limitations.push(format!(
                "claim count {} exceeded max_claims {}; partial coverage only",
                total_claims_len, settings.max_claims
            ));
        }

        let mut results = Vec::with_capacity(checked_claims.len() + truncated_claims.len());
        for claim in &checked_claims {
            if claim.operational_target.is_none()
                && (model_calls_used >= settings.max_model_calls || t0.elapsed() >= deadline)
            {
                coverage_complete = false;
                limitations.push(
                    "verification budget or deadline exhausted before all claims checked".into(),
                );
                results.push(ClaimCheckResult {
                    claim_text: claim.claim_text.clone(),
                    question: claim.question.clone(),
                    verdict: ClaimVerdict::NotChecked,
                    evidence_refs: Vec::new(),
                    method: "budget_exhausted".into(),
                    scope: "none".into(),
                    limitations: "budget_exhausted".into(),
                    cached: false,
                });
                continue;
            }

            let res = check_single_claim(
                store,
                embedder,
                vector_index,
                model_client,
                retrieval_filter,
                request_id,
                config_revision,
                claim,
                operational_evidence,
                &mut model_calls_used,
            )?;
            results.push(res);
        }
        for tc in truncated_claims {
            results.push(ClaimCheckResult {
                claim_text: tc.claim_text,
                question: tc.question,
                verdict: ClaimVerdict::NotChecked,
                evidence_refs: Vec::new(),
                method: "max_claims_exceeded".into(),
                scope: "none".into(),
                limitations: "max_claims_exceeded".into(),
                cached: false,
            });
        }

        // Step 7: Bounded repair if needed (at most max_repair_attempts, default 1).
        let (final_answer, draft_rejected, repair_attempts_used) = run_repair_step(
            model_client,
            settings,
            request_id,
            candidate_answer,
            operational_evidence,
            &checked_claims,
            &results,
            t0,
            deadline,
            &mut coverage_complete,
            &mut model_calls_used,
            &mut limitations,
        )?;

        let overall_status = if !coverage_complete {
            "partial_coverage"
        } else if results.is_empty() {
            "no_material_claims"
        } else if results
            .iter()
            .all(|r| r.verdict == ClaimVerdict::Supported)
        {
            "supported_by_cited_evidence"
        } else if results
            .iter()
            .any(|r| r.verdict == ClaimVerdict::Contradicted)
        {
            "contradicted_or_revised"
        } else {
            "insufficient_evidence_or_revised"
        };

        let report = EvidenceReport {
            turn_id: turn_id.to_string(),
            mode,
            overall_status: overall_status.to_string(),
            coverage_complete,
            claims: results,
            model_calls_used,
            repair_attempts_used,
            elapsed_ms: t0.elapsed().as_millis() as u64,
            limitations,
        };
        persist_report(store, turn_id, &report)?;

        Ok(VerificationOutcome {
            final_answer,
            draft_rejected,
            report,
        })
    }
}

fn append_uncovered_operational_claims(candidate_answer: &str, claims: &mut Vec<ExtractedClaim>) {
    let completed_ops: Vec<ParsedOperationalClaim> = parse_operational_claims(candidate_answer)
        .into_iter()
        .filter(|op| {
            matches!(
                op.tense,
                OperationalTense::PastCompleted | OperationalTense::Negated
            )
        })
        .collect();
    for op in completed_ops {
        let op_target = op.target.as_deref().unwrap_or("");
        let is_generic_placeholder = |t: &str| -> bool {
            matches!(
                t.trim().to_ascii_lowercase().as_str(),
                "" | "file"
                    | "task"
                    | "operation"
                    | "changes"
                    | "change"
                    | "tests"
                    | "test"
                    | "command"
                    | "script"
            )
        };
        let already_covered = claims.iter().any(|c| {
            let Some(ct) = c.operational_target.as_deref() else {
                return false;
            };
            parse_operational_claims(&c.claim_text).into_iter().any(|c_op| {
                if c_op.tense != op.tense || c_op.action != op.action {
                    return false;
                }
                let eff_target = if ct.is_empty() {
                    c_op.target.as_deref().unwrap_or("")
                } else {
                    ct
                };
                if eff_target.is_empty() && op_target.is_empty() {
                    return true;
                }
                if is_generic_placeholder(eff_target) && !is_generic_placeholder(op_target) {
                    return false;
                }
                (!op_target.is_empty()
                    && OperationalTruthGuard::target_matches(op_target, eff_target, &op.action))
                    || (!eff_target.is_empty()
                        && OperationalTruthGuard::target_matches(eff_target, op_target, &op.action))
            })
        });
        if !already_covered {
            claims.push(ExtractedClaim {
                claim_text: op.raw_span,
                question: format!(
                    "Did the current scoped request perform '{}' on '{}'?",
                    op.action,
                    op.target.as_deref().unwrap_or("unspecified target")
                ),
                entities: Vec::new(),
                numbers_units: Vec::new(),
                dates: Vec::new(),
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: Some(op.target.unwrap_or_default()),
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_repair_step(
    model_client: &dyn VerificationModelClient,
    settings: &VerificationSettings,
    request_id: &str,
    candidate_answer: &str,
    operational_evidence: &[OperationalEvidence],
    checked_claims: &[ExtractedClaim],
    results: &[ClaimCheckResult],
    t0: Instant,
    deadline: std::time::Duration,
    coverage_complete: &mut bool,
    model_calls_used: &mut usize,
    limitations: &mut Vec<String>,
) -> Result<(String, bool, usize), VerificationError> {
    let mut final_answer = candidate_answer.to_string();
    let mut repair_attempts_used = 0usize;
    let has_problem = !*coverage_complete
        || results.iter().any(|r| {
            matches!(
                r.verdict,
                ClaimVerdict::Contradicted | ClaimVerdict::InsufficientEvidence | ClaimVerdict::NotChecked
            )
        });

    let mut draft_rejected = false;
    if has_problem {
        if repair_attempts_used < settings.max_repair_attempts
            && *model_calls_used < settings.max_model_calls
            && t0.elapsed() < deadline
        {
            repair_attempts_used += 1;
            *model_calls_used += 1;
            match model_client.revise_answer(candidate_answer, results) {
                Ok(revised) => {
                    let supported_claims: Vec<&ExtractedClaim> = checked_claims
                        .iter()
                        .zip(results.iter())
                        .filter_map(|(c, r)| (r.verdict == ClaimVerdict::Supported).then_some(c))
                        .collect();
                    let revised_non_empty = !revised.trim().is_empty();
                    let revised_ops_ok = parse_operational_claims(&revised)
                        .into_iter()
                        .all(|op| match op.tense {
                            OperationalTense::PastCompleted => {
                                OperationalTruthGuard::check_parsed_claim(
                                    request_id,
                                    &op,
                                    operational_evidence,
                                ) == ClaimVerdict::Supported
                            }
                            OperationalTense::Negated => {
                                OperationalTruthGuard::check_parsed_claim(
                                    request_id,
                                    &op,
                                    operational_evidence,
                                ) != ClaimVerdict::Contradicted
                            }
                            OperationalTense::FutureOrPlanned
                            | OperationalTense::HypotheticalOrConditional => true,
                        });
                    let post_ok = if revised_non_empty
                        && revised_ops_ok
                        && *model_calls_used < settings.max_model_calls
                        && t0.elapsed() < deadline
                    {
                        *model_calls_used += 1;
                        match model_client.extract_claims(&revised) {
                            Ok(new_claims) => {
                                post_revision_claims_supported(&new_claims, &supported_claims)
                            }
                            Err(err) if err.to_ascii_lowercase().contains("cancelled") => {
                                return Err(VerificationError::Cancelled);
                            }
                            Err(_) => false,
                        }
                    } else {
                        false
                    };

                    if post_ok {
                        draft_rejected = true;
                        final_answer = revised;
                    } else {
                        draft_rejected = true;
                        *coverage_complete = false;
                        limitations.push(
                            "revision introduced unchecked claims or exceeded budget; returning honest uncertainty".into(),
                        );
                        final_answer = build_honest_fallback(results);
                    }
                }
                Err(e) => {
                    if e.to_ascii_lowercase().contains("cancelled") {
                        return Err(VerificationError::Cancelled);
                    }
                    draft_rejected = true;
                    limitations.push(format!("repair failed: {e}"));
                    final_answer = build_honest_fallback(results);
                }
            }
        } else {
            draft_rejected = true;
            final_answer = build_honest_fallback(results);
        }
    }

    Ok((final_answer, draft_rejected, repair_attempts_used))
}
