use rusqlite::{params, OptionalExtension};

use crate::embeddings::EmbeddingProvider;
use crate::retrieval::{HybridRetriever, RetrievalFilter, RetrievedEvidence, VectorIndex};
use crate::storage::SoulStore;

use super::dates::{
    date_specs_match, extract_date_specs_from_text, parse_canonical_date, CanonicalDateSpec,
};
use super::operational_parser::parse_operational_claims;
use super::operational_types::{OperationalEvidence, OperationalTense, OperationalTruthGuard};
use super::polarity::{
    check_evidence_polarity_consistency, check_qa_answer_polarity, validate_claim_polarity_flag,
};
use super::quantities::{
    extract_quantities_from_text, parse_quantity, quantities_match, CanonicalQuantity,
};
use super::report::compute_cache_key_with_evidence;
use super::{
    ClaimCheckResult, ClaimVerdict, EvidenceRef, ExtractedClaim, VerificationError,
    VerificationModelClient,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn check_single_claim(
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
        let parsed_ops = parse_operational_claims(&claim.claim_text);
        let (verdict, op_limitations) = if let Some(mut op) = parsed_ops
            .iter()
            .find(|c| c.tense == OperationalTense::PastCompleted)
            .cloned()
            .or_else(|| parsed_ops.into_iter().next())
        {
            if !target.is_empty() {
                op.target = Some(target.clone());
            }
            let raw_verdict =
                OperationalTruthGuard::check_parsed_claim(request_id, &op, operational_evidence);
            if raw_verdict == ClaimVerdict::NotChecked
                && op.tense != OperationalTense::PastCompleted
            {
                (
                    ClaimVerdict::Supported,
                    "Non-completed operational statement not contradicted by runtime evidence"
                        .into(),
                )
            } else {
                (
                    raw_verdict,
                    "Scoped to current request runtime evidence".into(),
                )
            }
        } else {
            (
                OperationalTruthGuard::check_claim(request_id, target, operational_evidence),
                "Scoped to current request runtime evidence".into(),
            )
        };
        return Ok(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict,
            evidence_refs: Vec::new(),
            method: "deterministic_operational_guard".into(),
            scope: request_id.into(),
            limitations: op_limitations,
            cached: false,
        });
    }

    // Retrieve independent evidence from store (memory + library chunks).
    let query = format!("{} {}", claim.question, claim.claim_text);
    let retrieved = HybridRetriever::search(store, embedder, vector_index, &query, filter)
        .map(|r| r.results)
        .unwrap_or_default();

    // Deterministic forged-citation & revision validation.
    let cited_subset: Vec<&RetrievedEvidence>;
    let scoped_retrieved: &[&RetrievedEvidence] = if let Some(ref cited_id) = claim.cited_source_id
    {
        let matching_source: Vec<&RetrievedEvidence> =
            retrieved.iter().filter(|e| &e.source_id == cited_id).collect();
        if matching_source.is_empty() {
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::InsufficientEvidence,
                evidence_refs: Vec::new(),
                method: "deterministic_citation_check".into(),
                scope: "cited_source".into(),
                limitations: format!(
                    "cited source '{cited_id}' not found in authoritative store"
                ),
                cached: false,
            });
        }
        if let Some(ref cited_rev) = claim.cited_revision {
            let rev_matched: Vec<&RetrievedEvidence> = matching_source
                .iter()
                .copied()
                .filter(|e| &e.source_revision == cited_rev)
                .collect();
            if rev_matched.is_empty() {
                let first = matching_source[0];
                return Ok(ClaimCheckResult {
                    claim_text: claim.claim_text.clone(),
                    question: claim.question.clone(),
                    verdict: ClaimVerdict::InsufficientEvidence,
                    evidence_refs: vec![EvidenceRef {
                        source_id: first.source_id.clone(),
                        source_revision: first.source_revision.clone(),
                        locator: first.locator.clone(),
                    }],
                    method: "deterministic_revision_check".into(),
                    scope: first.scope.clone(),
                    limitations: format!(
                        "cited revision '{cited_rev}' does not match current revision '{}'",
                        first.source_revision
                    ),
                    cached: false,
                });
            }
            cited_subset = rev_matched;
        } else {
            cited_subset = matching_source;
        }
        &cited_subset
    } else {
        cited_subset = retrieved.iter().collect();
        &cited_subset
    };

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

    // Check deterministic cache keyed by claim + polarity + evidence ids/text hashes + config revision.
    let cache_key =
        compute_cache_key_with_evidence(claim, &evidence_refs, &retrieved, config_revision);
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

    if let Some(early_reject) =
        check_deterministic_evidence_rules(claim, &retrieved, scoped_retrieved, &evidence_refs)
    {
        return Ok(early_reject);
    }

    // Fresh independent model verification (question + attributed evidence ONLY).
    *model_calls_used += 1;
    let mut extra_limitation: Option<String> = None;
    let mut qa_succeeded = false;
    let verdict = match model_client.verify_question_independently(&claim.question, &retrieved) {
        Ok(ans) => {
            qa_succeeded = true;
            if ans.contradicted {
                ClaimVerdict::Contradicted
            } else if ans.supported {
                if let Err(reason) = check_qa_answer_polarity(claim, &ans) {
                    extra_limitation = Some(reason);
                    ClaimVerdict::Contradicted
                } else {
                    ClaimVerdict::Supported
                }
            } else {
                ClaimVerdict::InsufficientEvidence
            }
        }
        Err(err) => {
            if err.to_ascii_lowercase().contains("cancelled") {
                return Err(VerificationError::Cancelled);
            }
            extra_limitation = Some(format!("independent QA call failed: {err}"));
            ClaimVerdict::InsufficientEvidence
        }
    };

    let res = ClaimCheckResult {
        claim_text: claim.claim_text.clone(),
        question: claim.question.clone(),
        verdict,
        evidence_refs,
        method: "cove_independent_qa + deterministic_checks".into(),
        scope: "supported_by_cited_evidence_at_revision".into(),
        limitations: extra_limitation.unwrap_or_else(|| {
            "Independent check uses the same base model; establishes source support at cited revision, not omniscience.".into()
        }),
        cached: false,
    };

    if qa_succeeded {
        if let Ok(json) = serde_json::to_string(&res) {
            let _ = store.conn().execute(
                "INSERT INTO verification_cache(cache_key, verdict_json, created_at)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(cache_key) DO UPDATE SET verdict_json = excluded.verdict_json, created_at = excluded.created_at",
                params![cache_key, json, SoulStore::now_secs()],
            );
        }
    }

    Ok(res)
}

fn check_deterministic_evidence_rules(
    claim: &ExtractedClaim,
    retrieved: &[RetrievedEvidence],
    scoped_retrieved: &[&RetrievedEvidence],
    evidence_refs: &[EvidenceRef],
) -> Option<ClaimCheckResult> {
    if let Err(reason) = validate_claim_polarity_flag(claim) {
        return Some(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict: ClaimVerdict::Contradicted,
            evidence_refs: evidence_refs.to_vec(),
            method: "deterministic_polarity_consistency_check".into(),
            scope: "claim_polarity".into(),
            limitations: reason,
            cached: false,
        });
    }

    if let Some(ref quote) = claim.quoted_span {
        let quote_found = scoped_retrieved.iter().any(|e| e.text.contains(quote.as_str()));
        if !quote_found {
            return Some(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs: evidence_refs.to_vec(),
                method: "deterministic_exact_quote".into(),
                scope: "library_and_memory".into(),
                limitations: "quoted span not found verbatim in cited sources".into(),
                cached: false,
            });
        }
    }

    let combined_text = scoped_retrieved
        .iter()
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let combined_lower = combined_text.to_lowercase();
    let evidence_quantities: Vec<CanonicalQuantity> = scoped_retrieved
        .iter()
        .flat_map(|e| extract_quantities_from_text(&e.text))
        .collect();

    for num_unit in &claim.numbers_units {
        let matched = if let Some(claim_q) = parse_quantity(num_unit) {
            evidence_quantities
                .iter()
                .any(|ev_q| quantities_match(&claim_q, ev_q))
        } else {
            combined_lower.contains(&num_unit.to_lowercase())
        };
        if !matched {
            return Some(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs: evidence_refs.to_vec(),
                method: "deterministic_number_unit_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!(
                    "claimed value '{num_unit}' absent or contradicted in retrieved sources"
                ),
                cached: false,
            });
        }
    }

    let evidence_dates: Vec<CanonicalDateSpec> = scoped_retrieved
        .iter()
        .flat_map(|e| extract_date_specs_from_text(&e.text))
        .collect();

    for date in &claim.dates {
        let matched = if let Some(date_spec) = parse_canonical_date(date) {
            evidence_dates
                .iter()
                .any(|ev_d| date_specs_match(&date_spec, ev_d))
        } else {
            combined_lower.contains(&date.to_lowercase())
        };
        if !matched {
            return Some(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs: evidence_refs.to_vec(),
                method: "deterministic_date_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!(
                    "claimed date '{date}' absent or contradicted in retrieved sources"
                ),
                cached: false,
            });
        }
    }

    if let Err(reason) = check_evidence_polarity_consistency(claim, retrieved) {
        return Some(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict: ClaimVerdict::Contradicted,
            evidence_refs: evidence_refs.to_vec(),
            method: "deterministic_evidence_polarity_check".into(),
            scope: "library_and_memory".into(),
            limitations: reason,
            cached: false,
        });
    }

    None
}
