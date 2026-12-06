use std::time::Instant;

use rusqlite::params;
use sha2::{Digest, Sha256};

use crate::retrieval::RetrievedEvidence;
use crate::storage::SoulStore;

use super::operational_parser::parse_operational_claims;
use super::operational_types::{OperationalEvidence, OperationalTense, OperationalTruthGuard, ParsedOperationalClaim};
use super::polarity::validate_claim_polarity_flag;
use super::{
    dedup_strings, ClaimCheckResult, ClaimVerdict, EvidenceRef, EvidenceReport, ExtractedClaim,
    VerificationError, VerificationMode, VerificationOutcome, VERIFIER_REVISION,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn run_non_full_cove_path(
    store: &SoulStore,
    mode: VerificationMode,
    turn_id: &str,
    request_id: &str,
    candidate_answer: &str,
    is_nvsr_fiction: bool,
    operational_evidence: &[OperationalEvidence],
    t0: Instant,
) -> Result<VerificationOutcome, VerificationError> {
    let completed_ops: Vec<ParsedOperationalClaim> = parse_operational_claims(candidate_answer)
        .into_iter()
        .filter(|op| {
            matches!(
                op.tense,
                OperationalTense::PastCompleted | OperationalTense::Negated
            )
        })
        .collect();
    let mut op_checks = Vec::new();
    for op in &completed_ops {
        let verdict =
            OperationalTruthGuard::check_parsed_claim(request_id, op, operational_evidence);
        op_checks.push(ClaimCheckResult {
            claim_text: op.raw_span.clone(),
            question: format!(
                "Did the current scoped request record '{}' on '{}'?",
                op.action,
                op.target.as_deref().unwrap_or("unspecified target")
            ),
            verdict,
            evidence_refs: Vec::new(),
            method: "deterministic_operational_guard".into(),
            scope: format!(
                "request={} action={} target={}",
                request_id,
                op.action,
                op.target.as_deref().unwrap_or("*")
            ),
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
    Ok(VerificationOutcome {
        final_answer,
        draft_rejected: any_op_fail,
        report,
    })
}

fn normalize_claim_text_for_match(s: &str) -> String {
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .trim_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '"' | '\'' | '`'))
        .trim()
        .to_lowercase()
}

pub(super) fn post_revision_claims_supported(
    new_claims: &[ExtractedClaim],
    supported_claims: &[&ExtractedClaim],
) -> bool {
    let supported_norms: Vec<(&ExtractedClaim, String)> = supported_claims
        .iter()
        .map(|&c| (c, normalize_claim_text_for_match(&c.claim_text)))
        .filter(|(_, norm)| !norm.is_empty())
        .collect();

    new_claims.iter().all(|nc| {
        let nc_norm = normalize_claim_text_for_match(&nc.claim_text);
        if nc_norm.is_empty() || validate_claim_polarity_flag(nc).is_err() {
            return false;
        }
        supported_norms.iter().any(|(sc, sc_norm)| {
            sc_norm == &nc_norm
                && sc.negated == nc.negated
                && nc
                    .quoted_span
                    .as_ref()
                    .is_none_or(|nq| sc.quoted_span.as_ref() == Some(nq))
                && nc
                    .cited_source_id
                    .as_ref()
                    .is_none_or(|ns| sc.cited_source_id.as_ref() == Some(ns))
                && nc
                    .cited_revision
                    .as_ref()
                    .is_none_or(|nr| sc.cited_revision.as_ref() == Some(nr))
                && nc.numbers_units.iter().all(|nu| {
                    sc.numbers_units
                        .iter()
                        .any(|su| su.eq_ignore_ascii_case(nu))
                })
                && nc
                    .dates
                    .iter()
                    .all(|nd| sc.dates.iter().any(|sd| sd.eq_ignore_ascii_case(nd)))
        })
    })
}

pub(super) fn compute_cache_key_with_evidence(
    claim: &ExtractedClaim,
    refs: &[EvidenceRef],
    retrieved: &[RetrievedEvidence],
    config_rev: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(claim.claim_text.as_bytes());
    hasher.update([0]);
    hasher.update(claim.question.as_bytes());
    hasher.update([0]);
    hasher.update([u8::from(claim.negated)]);
    match claim.quoted_span {
        Some(ref q) => {
            hasher.update([1]);
            hasher.update(q.as_bytes());
        }
        None => hasher.update([0]),
    }
    hasher.update([0]);
    for e in &claim.entities {
        hasher.update([1]);
        hasher.update(e.as_bytes());
    }
    hasher.update([0]);
    for n in &claim.numbers_units {
        hasher.update([1]);
        hasher.update(n.as_bytes());
    }
    hasher.update([0]);
    for d in &claim.dates {
        hasher.update([1]);
        hasher.update(d.as_bytes());
    }
    hasher.update([0]);
    for r in refs {
        hasher.update(r.source_id.as_bytes());
        hasher.update(b"@");
        hasher.update(r.source_revision.as_bytes());
        hasher.update(b"#");
        hasher.update(r.locator.as_bytes());
        hasher.update([0]);
    }
    for ev in retrieved {
        hasher.update(ev.id.as_bytes());
        hasher.update([0]);
        let txt_hash: [u8; 32] = Sha256::digest(ev.text.as_bytes()).into();
        hasher.update(txt_hash);
        hasher.update([0]);
    }
    hasher.update(VERIFIER_REVISION.as_bytes());
    hasher.update([0]);
    hasher.update(config_rev.as_bytes());
    let d: [u8; 32] = hasher.finalize().into();
    let hex: String = d.iter().map(|b| format!("{b:02x}")).collect();
    // Include all deduplicated source IDs as readable prefix so document updates can invalidate by LIKE '%doc_id%'.
    let src_tags = dedup_strings(refs.iter().map(|r| r.source_id.clone()).collect()).join(",");
    format!("{src_tags}::{hex}")
}

pub(super) fn build_honest_fallback(results: &[ClaimCheckResult]) -> String {
    let supported: Vec<&str> = results
        .iter()
        .filter(|r| r.verdict == ClaimVerdict::Supported)
        .map(|r| r.claim_text.as_str())
        .collect();
    let unverified_count = results
        .iter()
        .filter(|r| r.verdict != ClaimVerdict::Supported)
        .count();
    if supported.is_empty() {
        format!(
            "I could not verify those claims against available sources (withheld {unverified_count} unverified claim(s))."
        )
    } else {
        format!(
            "Verified from sources: {}. Withheld {unverified_count} unverified or contradicted claim(s).",
            supported.join("; ")
        )
    }
}

pub(super) fn persist_report(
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
