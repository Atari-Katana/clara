//! Bounded Chain-of-Verification (CoVe) & deterministic operational truth gates.
//!
//! Informed by Dhuliawala et al., ACL Findings 2024 ("Chain-of-Verification Reduces
//! Hallucination in Large Language Models", https://aclanthology.org/2024.findings-acl.212/).

mod claim_check;
mod cove;
mod dates;
mod operational_parser;
mod operational_target;
mod operational_types;
mod polarity;
mod quantities;
mod report;

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::retrieval::RetrievedEvidence;
use crate::storage::StorageError;

pub use cove::CoVeVerifier;
pub use dates::{dates_match, extract_dates_from_text, parse_canonical_date, CanonicalDate, CanonicalDateSpec};
pub use operational_parser::{contains_operational_claim, parse_operational_claims};
pub use operational_types::{
    OperationalEvidence, OperationalTense, OperationalTruthGuard, ParsedOperationalClaim,
};
pub use polarity::{
    check_evidence_polarity_consistency, check_qa_answer_polarity, detect_linguistic_polarity,
    validate_claim_polarity_flag, Polarity,
};
pub use quantities::{
    extract_quantities_from_text, parse_quantity, quantities_match, CanonicalQuantity,
    QuantityDimension,
};

pub const VERIFIER_REVISION: &str = "cove-clara-v2";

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
    Cancelled,
}

impl std::fmt::Display for VerificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VerificationError::Storage(e) => write!(f, "verification storage error: {e}"),
            VerificationError::Cancelled => write!(f, "verification cancelled"),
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

/// Ensures unique deduplicated list helper.
pub fn dedup_strings(items: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    items
        .into_iter()
        .filter(|s| seen.insert(s.clone()))
        .collect()
}

#[cfg(test)]
mod tests;
