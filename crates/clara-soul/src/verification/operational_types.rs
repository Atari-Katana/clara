use std::path::Path;

use serde::{Deserialize, Serialize};

use super::operational_parser::canonicalize_action;
use super::ClaimVerdict;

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

/// Grammatical/modality tense of a parsed operational claim.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum OperationalTense {
    PastCompleted,
    FutureOrPlanned,
    HypotheticalOrConditional,
    Negated,
}

/// Structured operational claim extracted from natural-language text.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedOperationalClaim {
    pub action: String,
    pub tense: OperationalTense,
    pub target: Option<String>,
    pub raw_span: String,
}

/// Deterministic guard: operational claims ("saved", "sent", "completed", "tests passed")
/// are valid only with matching current `(request_id, target, attempt_id)` runtime evidence.
pub struct OperationalTruthGuard;

impl OperationalTruthGuard {
    fn latest_matching_evidence(
        evidence_pool: &[OperationalEvidence],
        predicate: impl Fn(&OperationalEvidence) -> bool,
    ) -> Option<&OperationalEvidence> {
        evidence_pool
            .iter()
            .enumerate()
            .filter(|(_, e)| predicate(e))
            .max_by(|(ia, a), (ib, b)| a.timestamp.cmp(&b.timestamp).then_with(|| ia.cmp(ib)))
            .map(|(_, e)| e)
    }

    pub fn check_claim(
        current_request_id: &str,
        target: &str,
        evidence_pool: &[OperationalEvidence],
    ) -> ClaimVerdict {
        let matched = Self::latest_matching_evidence(evidence_pool, |e| {
            e.request_id == current_request_id
                && !e.attempt_id.is_empty()
                && (target.is_empty() || Self::target_matches(&e.target, target, ""))
        });
        match matched {
            Some(ev) if ev.succeeded => ClaimVerdict::Supported,
            Some(_) => ClaimVerdict::Contradicted,
            None => ClaimVerdict::InsufficientEvidence,
        }
    }

    /// Checks a structured `(action, tense, target)` operational claim against scoped
    /// [`OperationalEvidence`].
    pub fn check_parsed_claim(
        current_request_id: &str,
        claim: &ParsedOperationalClaim,
        evidence_pool: &[OperationalEvidence],
    ) -> ClaimVerdict {
        let find_match = || {
            Self::latest_matching_evidence(evidence_pool, |e| {
                e.request_id == current_request_id
                    && !e.attempt_id.is_empty()
                    && Self::action_matches(&e.action, &claim.action)
                    && claim
                        .target
                        .as_deref()
                        .is_none_or(|t| Self::target_matches(&e.target, t, &claim.action))
            })
        };

        match claim.tense {
            OperationalTense::PastCompleted => match find_match() {
                Some(ev) if ev.succeeded => ClaimVerdict::Supported,
                Some(_) => ClaimVerdict::Contradicted,
                None => ClaimVerdict::InsufficientEvidence,
            },
            OperationalTense::Negated => match find_match() {
                // Claim denies completion, yet scoped runtime evidence recorded success.
                Some(ev) if ev.succeeded => ClaimVerdict::Contradicted,
                _ => ClaimVerdict::NotChecked,
            },
            OperationalTense::FutureOrPlanned | OperationalTense::HypotheticalOrConditional => {
                ClaimVerdict::NotChecked
            }
        }
    }

    fn action_matches(evidence_action: &str, claim_action: &str) -> bool {
        let ev_canon = canonicalize_action(evidence_action);
        let cl_canon = canonicalize_action(claim_action);
        !ev_canon.is_empty() && ev_canon == cl_canon
    }

    pub(super) fn target_matches(evidence_target: &str, claim_target: &str, action: &str) -> bool {
        let ct = normalize_target_token(claim_target);
        if ct.is_empty() {
            return true;
        }
        let et = normalize_target_token(evidence_target);
        if et == ct {
            return true;
        }
        // Generic placeholder nouns ("the file", "the task", "tests") match scoped evidence
        // for the corresponding action when evidence names a concrete artifact or suite.
        if !et.is_empty() && matches!(ct.as_str(), "file" | "task" | "operation" | "changes") {
            return true;
        }
        if !et.is_empty()
            && canonicalize_action(action) == "test"
            && matches!(ct.as_str(), "test" | "tests" | "suite" | "checks")
        {
            return true;
        }
        // Basename match when one side is a path and the other is its file name.
        if (et.contains('/') || et.contains('\\')) != (ct.contains('/') || ct.contains('\\')) {
            let e_base = Path::new(&et)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            let c_base = Path::new(&ct)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if !e_base.is_empty() && e_base == c_base {
                return true;
            }
        }
        false
    }
}

fn normalize_target_token(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '`' | '"' | '\''))
        .to_ascii_lowercase()
}
