//! Bounded Chain-of-Verification (CoVe) & deterministic operational truth gates.
//!
//! Informed by Dhuliawala et al., ACL Findings 2024 ("Chain-of-Verification Reduces
//! Hallucination in Large Language Models", https://aclanthology.org/2024.findings-acl.212/).

use std::collections::HashSet;
use std::time::Instant;

use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::VerificationSettings;
use crate::embeddings::EmbeddingProvider;
use crate::retrieval::{HybridRetriever, RetrievalFilter, RetrievedEvidence, VectorIndex};
use crate::storage::{SoulStore, StorageError};

pub const VERIFIER_REVISION: &str = "cove-clara-v1";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum VerificationMode {
    Adaptive,
    Strict,
    Basic,
}

impl VerificationMode {
    pub fn parse(s: &str) -> Self {
        match s {
            "strict" => VerificationMode::Strict,
            "basic" => VerificationMode::Basic,
            _ => VerificationMode::Adaptive,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            VerificationMode::Adaptive => "adaptive",
            VerificationMode::Strict => "strict",
            VerificationMode::Basic => "basic",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ClaimVerdict {
    Supported,
    Contradicted,
    InsufficientEvidence,
    NotChecked,
}

/// Scoped runtime evidence authorizing an operational completion statement.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OperationalEvidence {
    pub request_id: String,
    pub target: String,
    pub attempt_id: String,
    pub action: String,
    pub succeeded: bool,
    pub detail: String,
    pub timestamp: i64,
}

/// Deterministic guard: operational claims ("saved", "sent", "completed", "tests passed")
/// are valid only with matching current `(request_id, target, attempt_id)` runtime evidence.
pub struct OperationalTruthGuard;

impl OperationalTruthGuard {
    pub fn check_claim(
        current_request_id: &str,
        target: &str,
        evidence_pool: &[OperationalEvidence],
    ) -> ClaimVerdict {
        let matched = evidence_pool.iter().find(|e| {
            e.request_id == current_request_id
                && !e.attempt_id.is_empty()
                && (target.is_empty() || e.target == target)
        });
        match matched {
            Some(ev) if ev.succeeded => ClaimVerdict::Supported,
            Some(_) => ClaimVerdict::Contradicted,
            None => ClaimVerdict::InsufficientEvidence,
        }
    }
}

/// Structured checkable claim extracted from a private candidate answer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExtractedClaim {
    pub claim_text: String,
    pub question: String,
    #[serde(default)]
    pub entities: Vec<String>,
    #[serde(default)]
    pub numbers_units: Vec<String>,
    #[serde(default)]
    pub dates: Vec<String>,
    #[serde(default)]
    pub negated: bool,
    #[serde(default)]
    pub quoted_span: Option<String>,
    #[serde(default)]
    pub cited_source_id: Option<String>,
    #[serde(default)]
    pub cited_revision: Option<String>,
    #[serde(default)]
    pub operational_target: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IndependentVerificationAnswer {
    pub supported: bool,
    pub contradicted: bool,
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EvidenceRef {
    pub source_id: String,
    pub source_revision: String,
    pub locator: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimCheckResult {
    pub claim_text: String,
    pub question: String,
    pub verdict: ClaimVerdict,
    pub evidence_refs: Vec<EvidenceRef>,
    pub method: String,
    pub scope: String,
    pub limitations: String,
    pub cached: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceReport {
    pub turn_id: String,
    pub mode: VerificationMode,
    pub overall_status: String,
    pub coverage_complete: bool,
    pub claims: Vec<ClaimCheckResult>,
    pub model_calls_used: usize,
    pub repair_attempts_used: usize,
    pub elapsed_ms: u64,
    pub limitations: Vec<String>,
}

/// Model client interface used by [`CoVeVerifier`] to run bounded independent requests
/// through the shared scheduler.
pub trait VerificationModelClient {
    /// Extracts structured checkable claims from `candidate_answer`.
    fn extract_claims(&self, candidate_answer: &str) -> Result<Vec<ExtractedClaim>, String>;

    /// Answers a single verification question given ONLY the question and attributed evidence
    /// (never the candidate draft or sibling answers).
    fn verify_question_independently(
        &self,
        question: &str,
        attributed_evidence: &[RetrievedEvidence],
    ) -> Result<IndependentVerificationAnswer, String>;

    /// Produces a bounded revision given verified/contradicted/insufficient claim statuses.
    fn revise_answer(
        &self,
        candidate_answer: &str,
        checks: &[ClaimCheckResult],
    ) -> Result<String, String>;
}

/// Outcome returned by [`CoVeVerifier::verify_turn`].
#[derive(Debug, Clone)]
pub struct VerificationOutcome {
    pub final_answer: String,
    pub draft_rejected: bool,
    pub report: EvidenceReport,
}

#[derive(Debug)]
pub enum VerificationError {
    Storage(StorageError),
}

impl std::fmt::Display for VerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VerificationError::Storage(e) => write!(f, "verification storage error: {e}"),
        }
    }
}

impl std::error::Error for VerificationError {}

impl From<StorageError> for VerificationError {
    fn from(value: StorageError) -> Self {
        VerificationError::Storage(value)
    }
}

impl From<rusqlite::Error> for VerificationError {
    fn from(value: rusqlite::Error) -> Self {
        VerificationError::Storage(StorageError::Sql(value))
    }
}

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
        let t0 = Instant::now();
        let mode = VerificationMode::parse(&settings.mode);
        let deadline = std::time::Duration::from_secs(settings.deadline_seconds.max(1));

        // Ordinary conversation or clearly scoped NVSR fiction skips expensive CoVe in Adaptive mode,
        // and never receives a "verified" badge.
        if !Self::should_run_full_cove(mode, has_doc_evidence, user_query, candidate_answer, is_nvsr_fiction) {
            let mut op_checks = Vec::new();
            if contains_operational_claim(candidate_answer) {
                let verdict = OperationalTruthGuard::check_claim(request_id, "", operational_evidence);
                op_checks.push(ClaimCheckResult {
                    claim_text: "operational_completion_claim".into(),
                    question: "Did the current scoped request record operational success?".into(),
                    verdict,
                    evidence_refs: Vec::new(),
                    method: "deterministic_operational_guard".into(),
                    scope: request_id.into(),
                    limitations: if mode == VerificationMode::Basic {
                        "basic mode: deeper semantic CoVe disabled".into()
                    } else {
                        "adaptive mode: deterministic check only".into()
                    },
                    cached: false,
                });
            }
            let any_op_fail = op_checks
                .iter()
                .any(|c| c.verdict != ClaimVerdict::Supported);
            let final_answer = if any_op_fail {
                "I cannot confirm that operation succeeded in the current request without matching runtime evidence.".to_string()
            } else {
                candidate_answer.to_string()
            };
            let status = if any_op_fail {
                "operational_claim_blocked"
            } else if mode == VerificationMode::Basic {
                "not_checked_basic_mode"
            } else if is_nvsr_fiction {
                "not_checked_nvsr_fiction"
            } else {
                "not_checked_conversational"
            };
            let report = EvidenceReport {
                turn_id: turn_id.to_string(),
                mode,
                overall_status: status.to_string(),
                coverage_complete: false,
                claims: op_checks,
                model_calls_used: 0,
                repair_attempts_used: 0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                limitations: vec![
                    "No full semantic CoVe executed on this turn; not marked verified.".into(),
                ],
            };
            persist_report(store, turn_id, &report)?;
            return Ok(VerificationOutcome {
                final_answer,
                draft_rejected: any_op_fail,
                report,
            });
        }

        // Step 2: Extract structured checkable claims (bounded JSON parsing).
        let mut model_calls_used = 1usize;
        let mut limitations = Vec::new();
        let mut claims = match model_client.extract_claims(candidate_answer) {
            Ok(c) => c,
            Err(err) => {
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

        if contains_operational_claim(candidate_answer)
            && !claims.iter().any(|c| c.operational_target.is_some())
        {
            claims.push(ExtractedClaim {
                claim_text: "Operational completion statement in candidate answer".into(),
                question: "Did the current scoped request perform this operation?".into(),
                entities: Vec::new(),
                numbers_units: Vec::new(),
                dates: Vec::new(),
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: Some(String::new()),
            });
        }

        let mut coverage_complete = true;
        if claims.len() > settings.max_claims {
            coverage_complete = false;
            limitations.push(format!(
                "claim count {} exceeded max_claims {}; partial coverage only",
                claims.len(),
                settings.max_claims
            ));
            claims.truncate(settings.max_claims);
        }

        let mut results = Vec::with_capacity(claims.len());
        for claim in &claims {
            if model_calls_used >= settings.max_model_calls || t0.elapsed() >= deadline {
                coverage_complete = false;
                limitations.push("verification budget or deadline exhausted before all claims checked".into());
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

        // Step 7: Bounded repair if needed (at most max_repair_attempts, default 1).
        let mut final_answer = candidate_answer.to_string();
        let mut repair_attempts_used = 0usize;
        let has_problem = results.iter().any(|r| {
            matches!(
                r.verdict,
                ClaimVerdict::Contradicted | ClaimVerdict::InsufficientEvidence | ClaimVerdict::NotChecked
            )
        });

        let mut draft_rejected = false;
        if has_problem {
            if repair_attempts_used < settings.max_repair_attempts
                && model_calls_used < settings.max_model_calls
                && t0.elapsed() < deadline
            {
                repair_attempts_used += 1;
                model_calls_used += 1;
                match model_client.revise_answer(candidate_answer, &results) {
                    Ok(revised) => {
                        // Recheck post-revision claim coverage: reject if revision introduced
                        // unchecked material claims not present in supported claims.
                        let supported_texts: Vec<String> = results
                            .iter()
                            .filter(|r| r.verdict == ClaimVerdict::Supported)
                            .map(|r| r.claim_text.to_lowercase())
                            .collect();
                        let post_ok = if model_calls_used < settings.max_model_calls {
                            model_calls_used += 1;
                            match model_client.extract_claims(&revised) {
                                Ok(new_claims) => new_claims.iter().all(|nc| {
                                    supported_texts.iter().any(|s| {
                                        s == &nc.claim_text.to_lowercase()
                                            || s.contains(&nc.claim_text.to_lowercase())
                                            || nc.claim_text.to_lowercase().contains(s)
                                    })
                                }),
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
                            coverage_complete = false;
                            limitations.push(
                                "revision introduced unchecked claims or exceeded budget; returning honest uncertainty".into(),
                            );
                            final_answer = build_honest_fallback(&results);
                        }
                    }
                    Err(e) => {
                        draft_rejected = true;
                        limitations.push(format!("repair failed: {e}"));
                        final_answer = build_honest_fallback(&results);
                    }
                }
            } else {
                draft_rejected = true;
                final_answer = build_honest_fallback(&results);
            }
        }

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

#[allow(clippy::too_many_arguments)]
fn check_single_claim(
    store: &SoulStore,
    embedder: &dyn EmbeddingProvider,
    vector_index: Option<&VectorIndex>,
    model_client: &dyn VerificationModelClient,
    filter: &RetrievalFilter,
    request_id: &str,
    config_revision: &str,
    claim: &ExtractedClaim,
    operational_evidence: &[OperationalEvidence],
    model_calls_used: &mut usize,
) -> Result<ClaimCheckResult, VerificationError> {
    if let Some(ref target) = claim.operational_target {
        let verdict = OperationalTruthGuard::check_claim(request_id, target, operational_evidence);
        return Ok(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict,
            evidence_refs: Vec::new(),
            method: "deterministic_operational_guard".into(),
            scope: request_id.into(),
            limitations: "Scoped to current request runtime evidence".into(),
            cached: false,
        });
    }

    // Retrieve independent evidence from store (memory + library chunks).
    let query = format!("{} {}", claim.question, claim.claim_text);
    let retrieved = HybridRetriever::search(store, embedder, vector_index, &query, filter)
        .map(|r| r.results)
        .unwrap_or_default();

    // Deterministic forged-citation & revision validation.
    if let Some(ref cited_id) = claim.cited_source_id {
        let matched = retrieved.iter().find(|e| &e.source_id == cited_id);
        match matched {
            None => {
                return Ok(ClaimCheckResult {
                    claim_text: claim.claim_text.clone(),
                    question: claim.question.clone(),
                    verdict: ClaimVerdict::InsufficientEvidence,
                    evidence_refs: Vec::new(),
                    method: "deterministic_citation_check".into(),
                    scope: "cited_source".into(),
                    limitations: format!("cited source '{cited_id}' not found in authoritative store"),
                    cached: false,
                });
            }
            Some(ev) => {
                if let Some(ref cited_rev) = claim.cited_revision {
                    if &ev.source_revision != cited_rev {
                        return Ok(ClaimCheckResult {
                            claim_text: claim.claim_text.clone(),
                            question: claim.question.clone(),
                            verdict: ClaimVerdict::InsufficientEvidence,
                            evidence_refs: vec![EvidenceRef {
                                source_id: ev.source_id.clone(),
                                source_revision: ev.source_revision.clone(),
                                locator: ev.locator.clone(),
                            }],
                            method: "deterministic_revision_check".into(),
                            scope: ev.scope.clone(),
                            limitations: format!(
                                "cited revision '{cited_rev}' does not match current revision '{}'",
                                ev.source_revision
                            ),
                            cached: false,
                        });
                    }
                }
            }
        }
    }

    if retrieved.is_empty() {
        return Ok(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict: ClaimVerdict::InsufficientEvidence,
            evidence_refs: Vec::new(),
            method: "retrieval_empty".into(),
            scope: "none".into(),
            limitations: "no authoritative source evidence retrieved".into(),
            cached: false,
        });
    }

    let evidence_refs: Vec<EvidenceRef> = retrieved
        .iter()
        .map(|e| EvidenceRef {
            source_id: e.source_id.clone(),
            source_revision: e.source_revision.clone(),
            locator: e.locator.clone(),
        })
        .collect();

    // Check deterministic cache keyed by claim + source revisions + verifier/config revision.
    let cache_key = compute_cache_key(&claim.claim_text, &evidence_refs, config_revision);
    if let Some(cached_json) = store
        .conn()
        .query_row(
            "SELECT verdict_json FROM verification_cache WHERE cache_key = ?1",
            params![cache_key],
            |r| r.get::<_, String>(0),
        )
        .optional()?
    {
        if let Ok(mut cached_res) = serde_json::from_str::<ClaimCheckResult>(&cached_json) {
            cached_res.cached = true;
            return Ok(cached_res);
        }
    }

    // Deterministic exact-quotation check if a quoted_span was claimed.
    if let Some(ref quote) = claim.quoted_span {
        let quote_found = retrieved.iter().any(|e| e.text.contains(quote.as_str()));
        if !quote_found {
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs,
                method: "deterministic_exact_quote".into(),
                scope: "library_and_memory".into(),
                limitations: "quoted span not found verbatim in cited sources".into(),
                cached: false,
            });
        }
    }

    // Deterministic number/unit/date check against combined retrieved text.
    let combined_text = retrieved
        .iter()
        .map(|e| e.text.to_lowercase())
        .collect::<Vec<_>>()
        .join("\n");
    for num_unit in &claim.numbers_units {
        if !combined_text.contains(&num_unit.to_lowercase()) {
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs,
                method: "deterministic_number_unit_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!("claimed value '{num_unit}' absent or contradicted in retrieved sources"),
                cached: false,
            });
        }
    }
    for date in &claim.dates {
        if !combined_text.contains(&date.to_lowercase()) {
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs,
                method: "deterministic_date_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!("claimed date '{date}' absent or contradicted in retrieved sources"),
                cached: false,
            });
        }
    }

    // Fresh independent model verification (question + attributed evidence ONLY).
    *model_calls_used += 1;
    let verdict = match model_client.verify_question_independently(&claim.question, &retrieved) {
        Ok(ans) => {
            if ans.contradicted {
                ClaimVerdict::Contradicted
            } else if ans.supported {
                ClaimVerdict::Supported
            } else {
                ClaimVerdict::InsufficientEvidence
            }
        }
        Err(_) => ClaimVerdict::InsufficientEvidence,
    };

    let res = ClaimCheckResult {
        claim_text: claim.claim_text.clone(),
        question: claim.question.clone(),
        verdict,
        evidence_refs,
        method: "cove_independent_qa + deterministic_checks".into(),
        scope: "supported_by_cited_evidence_at_revision".into(),
        limitations: "Independent check uses the same base model; establishes source support at cited revision, not omniscience.".into(),
        cached: false,
    };

    if let Ok(json) = serde_json::to_string(&res) {
        let _ = store.conn().execute(
            "INSERT INTO verification_cache(cache_key, verdict_json, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(cache_key) DO UPDATE SET verdict_json = excluded.verdict_json",
            params![cache_key, json, SoulStore::now_secs()],
        );
    }

    Ok(res)
}

fn contains_operational_claim(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PATTERNS: &[&str] = &[
        "i saved",
        "has been saved",
        "successfully saved",
        "i sent",
        "has been sent",
        "tests passed",
        "all tests pass",
        "completed the task",
        "wrote the file",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn compute_cache_key(claim: &str, refs: &[EvidenceRef], config_rev: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(claim.as_bytes());
    hasher.update([0]);
    for r in refs {
        hasher.update(r.source_id.as_bytes());
        hasher.update(b"@");
        hasher.update(r.source_revision.as_bytes());
        hasher.update([0]);
    }
    hasher.update(VERIFIER_REVISION.as_bytes());
    hasher.update([0]);
    hasher.update(config_rev.as_bytes());
    let d: [u8; 32] = hasher.finalize().into();
    let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
    // Include source IDs as readable prefix so document updates can invalidate by LIKE '%doc_id%'.
    let src_tags: String = refs
        .iter()
        .take(3)
        .map(|r| r.source_id.as_str())
        .collect::<Vec<_>>()
        .join(",");
    format!("{src_tags}::{hex}")
}

fn build_honest_fallback(results: &[ClaimCheckResult]) -> String {
    let supported: Vec<&str> = results
        .iter()
        .filter(|r| r.verdict == ClaimVerdict::Supported)
        .map(|r| r.claim_text.as_str())
        .collect();
    let unverified: Vec<&str> = results
        .iter()
        .filter(|r| r.verdict != ClaimVerdict::Supported)
        .map(|r| r.claim_text.as_str())
        .collect();
    if supported.is_empty() {
        format!(
            "I could not verify those claims against available sources ({}).",
            unverified.join("; ")
        )
    } else {
        format!(
            "Verified from sources: {}. Unverified or contradicted (withheld): {}.",
            supported.join("; "),
            unverified.join("; ")
        )
    }
}

fn persist_report(
    store: &SoulStore,
    turn_id: &str,
    report: &EvidenceReport,
) -> Result<(), VerificationError> {
    let json = serde_json::to_string(report).unwrap_or_else(|_| "{}".into());
    store.conn().execute(
        "INSERT INTO verification_reports(turn_id, mode, report_json, created_at)
         VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT(turn_id) DO UPDATE SET report_json = excluded.report_json",
        params![turn_id, report.mode.as_str(), json, SoulStore::now_secs()],
    )?;
    Ok(())
}

/// Ensures unique deduplicated list helper.
pub fn dedup_strings(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items
        .into_iter()
        .filter(|s| seen.insert(s.clone()))
        .collect()
}
