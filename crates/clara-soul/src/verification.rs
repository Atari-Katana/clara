//! Bounded Chain-of-Verification (CoVe) & deterministic operational truth gates.
//!
//! Informed by Dhuliawala et al., ACL Findings 2024 ("Chain-of-Verification Reduces
//! Hallucination in Large Language Models", https://aclanthology.org/2024.findings-acl.212/).

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::VerificationSettings;
use crate::embeddings::EmbeddingProvider;
use crate::retrieval::{HybridRetriever, RetrievalFilter, RetrievedEvidence, VectorIndex};
use crate::storage::{SoulStore, StorageError};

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
    pub fn check_claim(
        current_request_id: &str,
        target: &str,
        evidence_pool: &[OperationalEvidence],
    ) -> ClaimVerdict {
        let matched = evidence_pool.iter().find(|e| {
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
            evidence_pool.iter().find(|e| {
                e.request_id == current_request_id
                    && !e.attempt_id.is_empty()
                    && Self::action_matches(&e.action, &claim.action)
                    && claim
                        .target
                        .as_deref()
                        .map_or(true, |t| Self::target_matches(&e.target, t, &claim.action))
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

    fn target_matches(evidence_target: &str, claim_target: &str, action: &str) -> bool {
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
        if !et.is_empty()
            && matches!(ct.as_str(), "file" | "task" | "operation" | "changes")
        {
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

// ============================================================================
// Structured Quantity + Unit Normalization
// ============================================================================

/// Canonical physical/numeric dimension for parsed quantities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantityDimension {
    StorageBytes,
    TimeSeconds,
    FrequencyHz,
    Percent,
    Dimensionless,
    Custom(String),
}

/// Parsed quantity normalized into canonical base units for its [`QuantityDimension`].
#[derive(Debug, Clone, PartialEq)]
pub struct CanonicalQuantity {
    pub value: f64,
    pub dimension: QuantityDimension,
    pub raw: String,
}

/// Parses a single numeric quantity + optional unit into a [`CanonicalQuantity`].
///
/// Storage units (`B`, `KB`, `MB`, `GB`, `TB`, `KiB`, `MiB`, `GiB`, `TiB`) normalize to bytes
/// using binary powers of 1024 so `16384 MB == 16 GB`. Time units (`ns`, `us`, `ms`, `s`, `min`,
/// `h`) normalize to seconds; frequency units (`Hz`, `kHz`, `MHz`, `GHz`) normalize to Hz;
/// percentages preserve their percent value; bare numbers become [`QuantityDimension::Dimensionless`].
pub fn parse_quantity(input: &str) -> Option<CanonicalQuantity> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (num_val, consumed) = parse_leading_number(trimmed)?;
    let rest = trimmed[consumed..].trim();
    if rest.is_empty() {
        return Some(CanonicalQuantity {
            value: num_val,
            dimension: QuantityDimension::Dimensionless,
            raw: trimmed.to_string(),
        });
    }
    // Reject trailing unrelated prose if more than one unit word remains in a standalone parse.
    let unit_token = rest.trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | ')' | ']'));
    if unit_token.is_empty() || unit_token.contains(char::is_whitespace) {
        return None;
    }
    let (dim, scale) = normalize_unit(unit_token);
    let canonical = num_val * scale;
    if !canonical.is_finite() {
        return None;
    }
    Some(CanonicalQuantity {
        value: canonical,
        dimension: dim,
        raw: trimmed.to_string(),
    })
}

/// Compares two [`CanonicalQuantity`] values within floating-point tolerance.
pub fn quantities_match(a: &CanonicalQuantity, b: &CanonicalQuantity) -> bool {
    if a.dimension != b.dimension {
        return false;
    }
    let diff = (a.value - b.value).abs();
    let scale = a.value.abs().max(b.value.abs()).max(1.0);
    diff <= 1e-9 + 1e-5 * scale
}

/// Extracts all structured quantities from free-form evidence text, skipping date spans
/// and identifier-embedded digits (e.g. `v2`, `sha256`).
pub fn extract_quantities_from_text(text: &str) -> Vec<CanonicalQuantity> {
    let date_spans = extract_date_byte_spans(text);
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if date_spans.iter().any(|&(s, e)| i >= s && i < e) {
            i += 1;
            continue;
        }
        // Check valid start boundary before a number (or leading '-' / '+').
        let ch = bytes[i];
        let is_num_start = ch.is_ascii_digit()
            || ((ch == b'-' || ch == b'+')
                && i + 1 < bytes.len()
                && bytes[i + 1].is_ascii_digit());
        if !is_num_start {
            i += 1;
            continue;
        }
        if i > 0 {
            let prev = bytes[i - 1];
            let valid_boundary = prev >= 0x80
                || prev.is_ascii_whitespace()
                || matches!(prev, b'(' | b'[' | b'{' | b'=' | b':' | b',' | b'$' | b'>' | b'<');
            if !valid_boundary {
                i += 1;
                continue;
            }
        }

        if let Some((num_val, num_len)) = parse_leading_number(&text[i..]) {
            let after_num = i + num_len;
            // Skip dotted version triples like 1.2.3 or IP fragments.
            if after_num < bytes.len() && bytes[after_num] == b'.'
                && after_num + 1 < bytes.len()
                && bytes[after_num + 1].is_ascii_digit()
            {
                i = after_num + 1;
                continue;
            }
            // Skip numbers immediately attached to '-' followed by alphanumeric (e.g. 5060-Ti).
            if after_num < bytes.len() && bytes[after_num] == b'-'
                && after_num + 1 < bytes.len()
                && bytes[after_num + 1].is_ascii_alphanumeric()
            {
                i = after_num + 1;
                continue;
            }

            // Look for an optional unit token after optional horizontal whitespace.
            let mut ws_end = after_num;
            while ws_end < bytes.len() && (bytes[ws_end] == b' ' || bytes[ws_end] == b'\t') {
                ws_end += 1;
            }

            let mut unit_end = ws_end;
            for (rel_idx, c) in text[ws_end..].char_indices() {
                if c.is_ascii_alphanumeric() || matches!(c, '%' | 'µ' | 'μ') {
                    unit_end = ws_end + rel_idx + c.len_utf8();
                } else {
                    break;
                }
            }

            if unit_end > ws_end {
                let unit_str = &text[ws_end..unit_end];
                if is_known_unit(unit_str) {
                    let (dim, scale) = normalize_unit(unit_str);
                    let val = num_val * scale;
                    if val.is_finite() {
                        out.push(CanonicalQuantity {
                            value: val,
                            dimension: dim,
                            raw: text[i..unit_end].to_string(),
                        });
                    }
                    i = unit_end;
                    continue;
                }
                // Non-dimensional unit word (e.g. "16 cores"): emit both Custom("cores") and Dimensionless(16).
                out.push(CanonicalQuantity {
                    value: num_val,
                    dimension: QuantityDimension::Custom(unit_str.to_lowercase()),
                    raw: text[i..unit_end].to_string(),
                });
                out.push(CanonicalQuantity {
                    value: num_val,
                    dimension: QuantityDimension::Dimensionless,
                    raw: text[i..after_num].to_string(),
                });
                i = after_num;
                continue;
            }

            out.push(CanonicalQuantity {
                value: num_val,
                dimension: QuantityDimension::Dimensionless,
                raw: text[i..after_num].to_string(),
            });
            i = after_num;
        } else {
            i += 1;
        }
    }

    out
}

fn parse_leading_number(s: &str) -> Option<(f64, usize)> {
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    if idx < bytes.len() && (bytes[idx] == b'+' || bytes[idx] == b'-') {
        idx += 1;
    }
    let int_start = idx;
    let mut saw_digit = false;
    let mut clean = String::new();
    if idx > 0 && bytes[0] == b'-' {
        clean.push('-');
    }

    while idx < bytes.len() {
        let b = bytes[idx];
        if b.is_ascii_digit() {
            saw_digit = true;
            clean.push(b as char);
            idx += 1;
        } else if b == b','
            && idx > int_start
            && idx + 3 < bytes.len()
            && bytes[idx + 1].is_ascii_digit()
            && bytes[idx + 2].is_ascii_digit()
            && bytes[idx + 3].is_ascii_digit()
            && (idx + 4 >= bytes.len() || !bytes[idx + 4].is_ascii_digit())
        {
            // Thousand-separator comma (e.g. 16,384)
            idx += 1;
        } else {
            break;
        }
    }

    if !saw_digit {
        return None;
    }

    if idx + 1 < bytes.len() && bytes[idx] == b'.' && bytes[idx + 1].is_ascii_digit() {
        clean.push('.');
        idx += 1;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            clean.push(bytes[idx] as char);
            idx += 1;
        }
    }

    let val: f64 = clean.parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some((val, idx))
}

fn is_known_unit(unit: &str) -> bool {
    !matches!(normalize_unit(unit).0, QuantityDimension::Custom(_))
}

fn normalize_unit(unit: &str) -> (QuantityDimension, f64) {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const TIB: f64 = 1024.0 * 1024.0 * 1024.0 * 1024.0;

    match unit.to_lowercase().as_str() {
        // Storage / Memory (binary powers so 16384 MB == 16 GB)
        "b" | "byte" | "bytes" => (QuantityDimension::StorageBytes, 1.0),
        "kb" | "kib" | "kilobyte" | "kilobytes" | "kibibyte" | "kibibytes" => {
            (QuantityDimension::StorageBytes, KIB)
        }
        "mb" | "mib" | "megabyte" | "megabytes" | "mebibyte" | "mebibytes" => {
            (QuantityDimension::StorageBytes, MIB)
        }
        "gb" | "gib" | "gigabyte" | "gigabytes" | "gibibyte" | "gibibytes" => {
            (QuantityDimension::StorageBytes, GIB)
        }
        "tb" | "tib" | "terabyte" | "terabytes" | "tebibyte" | "tebibytes" => {
            (QuantityDimension::StorageBytes, TIB)
        }

        // Time
        "ns" | "nanosecond" | "nanoseconds" => (QuantityDimension::TimeSeconds, 1e-9),
        "us" | "µs" | "μs" | "microsecond" | "microseconds" => {
            (QuantityDimension::TimeSeconds, 1e-6)
        }
        "ms" | "millisecond" | "milliseconds" => (QuantityDimension::TimeSeconds, 1e-3),
        "s" | "sec" | "secs" | "second" | "seconds" => (QuantityDimension::TimeSeconds, 1.0),
        "min" | "mins" | "minute" | "minutes" => (QuantityDimension::TimeSeconds, 60.0),
        "h" | "hr" | "hrs" | "hour" | "hours" => (QuantityDimension::TimeSeconds, 3600.0),

        // Frequency
        "hz" | "hertz" => (QuantityDimension::FrequencyHz, 1.0),
        "khz" | "kilohertz" => (QuantityDimension::FrequencyHz, 1e3),
        "mhz" | "megahertz" => (QuantityDimension::FrequencyHz, 1e6),
        "ghz" | "gigahertz" => (QuantityDimension::FrequencyHz, 1e9),

        // Percentages
        "%" | "percent" | "pct" => (QuantityDimension::Percent, 1.0),

        other => (QuantityDimension::Custom(other.to_string()), 1.0),
    }
}

// ============================================================================
// Structured ISO-8601 & Calendar Date Extraction + Comparison
// ============================================================================

/// Validated calendar date in canonical `(year, month, day)` form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CanonicalDate {
    pub year: i32,
    pub month: u8,
    pub day: u8,
}

/// Parsed date specification from a claim (exact date or year+month).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CanonicalDateSpec {
    Exact(CanonicalDate),
    YearMonth { year: i32, month: u8 },
}

/// Parses an ISO-8601 (`YYYY-MM-DD`, `YYYY/MM/DD`), `Month DD, YYYY`, `DD Mon YYYY`,
/// or `Month YYYY` date string into a [`CanonicalDateSpec`].
pub fn parse_canonical_date(input: &str) -> Option<CanonicalDateSpec> {
    let trimmed = input
        .trim()
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';'));
    if trimmed.is_empty() {
        return None;
    }
    let extracted = extract_dates_with_spans(trimmed);
    if extracted.len() == 1 {
        let (s, e, date) = extracted[0];
        let remainder = trimmed[e..].trim();
        let prefix = trimmed[..s].trim();
        // Accept full-string date or ISO timestamp prefix like 2026-03-15T10:30:00Z
        if prefix.is_empty()
            && (remainder.is_empty()
                || remainder.starts_with('T')
                || remainder.starts_with('t'))
        {
            return Some(CanonicalDateSpec::Exact(date));
        }
    }

    // Support Month YYYY (e.g., "March 2026") or YYYY-MM (e.g., "2026-03")
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() == 2 {
        if let (Some(month), Some(year)) =
            (parse_month_name(tokens[0]), parse_4digit_year(tokens[1]))
        {
            return Some(CanonicalDateSpec::YearMonth { year, month });
        }
    }
    if trimmed.len() == 7 {
        let bytes = trimmed.as_bytes();
        if (bytes[4] == b'-' || bytes[4] == b'/')
            && bytes[..4].iter().all(|b| b.is_ascii_digit())
            && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        {
            let year: i32 = trimmed[..4].parse().ok()?;
            let month: u8 = trimmed[5..7].parse().ok()?;
            if (1..=12).contains(&month) && (1000..=2999).contains(&year) {
                return Some(CanonicalDateSpec::YearMonth { year, month });
            }
        }
    }
    None
}

/// Checks whether a candidate [`CanonicalDate`] from retrieved evidence matches `spec`.
pub fn dates_match(spec: &CanonicalDateSpec, candidate: &CanonicalDate) -> bool {
    match *spec {
        CanonicalDateSpec::Exact(d) => d == *candidate,
        CanonicalDateSpec::YearMonth { year, month } => {
            candidate.year == year && candidate.month == month
        }
    }
}

/// Extracts all valid calendar dates from free-form text in canonical [`CanonicalDate`] form.
pub fn extract_dates_from_text(text: &str) -> Vec<CanonicalDate> {
    extract_dates_with_spans(text)
        .into_iter()
        .map(|(_, _, d)| d)
        .collect()
}

fn extract_date_byte_spans(text: &str) -> Vec<(usize, usize)> {
    extract_dates_with_spans(text)
        .into_iter()
        .map(|(s, e, _)| (s, e))
        .collect()
}

fn extract_dates_with_spans(text: &str) -> Vec<(usize, usize, CanonicalDate)> {
    let mut results: Vec<(usize, usize, CanonicalDate)> = Vec::new();
    let bytes = text.as_bytes();

    // Pass 1: Numeric ISO-8601 YYYY-MM-DD or YYYY/MM/DD
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
            && i + 4 < bytes.len()
            && (bytes[i + 4] == b'-' || bytes[i + 4] == b'/')
        {
            let sep = bytes[i + 4];
            let year: i32 = text[i..i + 4].parse().unwrap_or(0);
            if (1000..=2999).contains(&year) {
                if let Some((month, m_end)) = parse_1_or_2_digits(bytes, i + 5) {
                    if m_end < bytes.len() && bytes[m_end] == sep {
                        if let Some((day, d_end)) = parse_1_or_2_digits(bytes, m_end + 1) {
                            let valid_end = d_end >= bytes.len()
                                || (!bytes[d_end].is_ascii_digit()
                                    && bytes[d_end] != b'-'
                                    && bytes[d_end] != b'/');
                            if valid_end && is_valid_calendar_date(year, month as u8, day as u8) {
                                results.push((
                                    i,
                                    d_end,
                                    CanonicalDate {
                                        year,
                                        month: month as u8,
                                        day: day as u8,
                                    },
                                ));
                                i = d_end;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    // Tokenize words with exact byte spans for calendar formats:
    // - Month DD, YYYY / Month DDth YYYY
    // - DD Month YYYY / DD-Mon-YYYY / DDth of Month, YYYY
    let spans = tokenize_with_spans(text);
    let mut idx = 0usize;
    while idx < spans.len() {
        let (s0, e0, tok0) = spans[idx];

        // Case A: Month DD[,] YYYY
        if let Some(month) = parse_month_name(tok0) {
            if idx + 2 < spans.len() {
                let (_, _, tok1) = spans[idx + 1];
                let (_, e2, tok2) = spans[idx + 2];
                if let (Some(day), Some(year)) = (parse_day_token(tok1), parse_4digit_year(tok2)) {
                    if is_valid_calendar_date(year, month, day)
                        && !overlaps_span(&results, s0, e2)
                    {
                        results.push((s0, e2, CanonicalDate { year, month, day }));
                        idx += 3;
                        continue;
                    }
                }
            }
        }

        // Case B: DD [of] Month[,] YYYY
        if let Some(day) = parse_day_token(tok0) {
            // Check DD-Mon-YYYY inside a single hyphenated token if needed, or spaced tokens
            if idx + 2 < spans.len() {
                let (_, _, tok1) = spans[idx + 1];
                if tok1.eq_ignore_ascii_case("of") && idx + 3 < spans.len() {
                    let (_, _, tok2) = spans[idx + 2];
                    let (_, e3, tok3) = spans[idx + 3];
                    if let (Some(month), Some(year)) =
                        (parse_month_name(tok2), parse_4digit_year(tok3))
                    {
                        if is_valid_calendar_date(year, month, day)
                            && !overlaps_span(&results, s0, e3)
                        {
                            results.push((s0, e3, CanonicalDate { year, month, day }));
                            idx += 4;
                            continue;
                        }
                    }
                } else {
                    let (_, e2, tok2) = spans[idx + 2];
                    if let (Some(month), Some(year)) =
                        (parse_month_name(tok1), parse_4digit_year(tok2))
                    {
                        if is_valid_calendar_date(year, month, day)
                            && !overlaps_span(&results, s0, e2)
                        {
                            results.push((s0, e2, CanonicalDate { year, month, day }));
                            idx += 3;
                            continue;
                        }
                    }
                }
            }
        }

        // Case C: Hyphenated DD-Mon-YYYY (e.g., 15-Mar-2026)
        if tok0.contains('-') {
            let parts: Vec<&str> = tok0.split('-').collect();
            if parts.len() == 3 {
                if let (Some(day), Some(month), Some(year)) = (
                    parse_day_token(parts[0]),
                    parse_month_name(parts[1]),
                    parse_4digit_year(parts[2]),
                ) {
                    if is_valid_calendar_date(year, month, day)
                        && !overlaps_span(&results, s0, e0)
                    {
                        results.push((s0, e0, CanonicalDate { year, month, day }));
                        idx += 1;
                        continue;
                    }
                }
            }
        }

        idx += 1;
    }

    results.sort_by_key(|&(s, _, _)| s);
    results
}

fn overlaps_span(existing: &[(usize, usize, CanonicalDate)], s: usize, e: usize) -> bool {
    existing.iter().any(|&(es, ee, _)| s < ee && e > es)
}

fn tokenize_with_spans(text: &str) -> Vec<(usize, usize, &str)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, c) in text.char_indices() {
        let is_sep = c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | ';');
        if is_sep {
            if let Some(s) = start.take() {
                let tok = trim_date_punct(&text[s..idx]);
                if !tok.is_empty() {
                    spans.push((s, idx, tok));
                }
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        let tok = trim_date_punct(&text[s..]);
        if !tok.is_empty() {
            spans.push((s, text.len(), tok));
        }
    }
    spans
}

fn trim_date_punct(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ',' | '.' | ':' | ';' | '!' | '?' | '"' | '\''))
}

fn parse_1_or_2_digits(bytes: &[u8], start: usize) -> Option<(u32, usize)> {
    if start >= bytes.len() || !bytes[start].is_ascii_digit() {
        return None;
    }
    let mut end = start + 1;
    if end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    let val = std::str::from_utf8(&bytes[start..end])
        .ok()?
        .parse::<u32>()
        .ok()?;
    Some((val, end))
}

fn parse_month_name(tok: &str) -> Option<u8> {
    let clean = tok.trim_end_matches('.').to_ascii_lowercase();
    match clean.as_str() {
        "january" | "jan" => Some(1),
        "february" | "feb" => Some(2),
        "march" | "mar" => Some(3),
        "april" | "apr" => Some(4),
        "may" => Some(5),
        "june" | "jun" => Some(6),
        "july" | "jul" => Some(7),
        "august" | "aug" => Some(8),
        "september" | "sep" | "sept" => Some(9),
        "october" | "oct" => Some(10),
        "november" | "nov" => Some(11),
        "december" | "dec" => Some(12),
        _ => None,
    }
}

fn parse_day_token(tok: &str) -> Option<u8> {
    let clean = tok
        .trim_end_matches(',')
        .to_ascii_lowercase();
    let digits = clean
        .strip_suffix("st")
        .or_else(|| clean.strip_suffix("nd"))
        .or_else(|| clean.strip_suffix("rd"))
        .or_else(|| clean.strip_suffix("th"))
        .unwrap_or(&clean);
    if digits.is_empty() || digits.len() > 2 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let day: u8 = digits.parse().ok()?;
    if (1..=31).contains(&day) {
        Some(day)
    } else {
        None
    }
}

fn parse_4digit_year(tok: &str) -> Option<i32> {
    let clean = trim_date_punct(tok);
    if clean.len() != 4 || !clean.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let year: i32 = clean.parse().ok()?;
    if (1000..=2999).contains(&year) {
        Some(year)
    } else {
        None
    }
}

fn is_valid_calendar_date(year: i32, month: u8, day: u8) -> bool {
    if !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

// ============================================================================
// Independent Negation & Polarity Consistency Check
// ============================================================================

/// Grammatical/propositional polarity detected from linguistic cues.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Polarity {
    Affirmative,
    Negated,
}

/// Detects linguistic negation cues in an English statement or question.
pub fn detect_linguistic_polarity(text: &str) -> Polarity {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();

    for idx in 0..words.len() {
        let w = words[idx];
        let next = words.get(idx + 1).copied().unwrap_or("");
        let prev = if idx > 0 { words[idx - 1] } else { "" };

        // Ignore "not only ... but" additive constructions.
        if w == "not" && next == "only" && words[idx + 1..].contains(&"but") {
            continue;
        }
        // Ignore "no. 1" number abbreviations ("no" followed by purely numeric token).
        if w == "no" && !next.is_empty() && next.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        // Ignore benign "no error(s)/issue(s)/contradiction(s)/discrepancy" phrases in rationales.
        if (w == "no" || w == "without")
            && matches!(
                next,
                "error"
                    | "errors"
                    | "issue"
                    | "issues"
                    | "warning"
                    | "warnings"
                    | "problem"
                    | "problems"
                    | "incident"
                    | "contradiction"
                    | "contradictions"
                    | "discrepancy"
                    | "discrepancies"
            )
        {
            continue;
        }
        // Ignore "not contradicted" in verification rationales.
        if w == "not" && next == "contradicted" {
            continue;
        }

        if matches!(
            w,
            "not"
                | "no"
                | "never"
                | "neither"
                | "nor"
                | "none"
                | "nothing"
                | "nobody"
                | "nowhere"
                | "cannot"
                | "can't"
                | "won't"
                | "wouldn't"
                | "shouldn't"
                | "couldn't"
                | "didn't"
                | "doesn't"
                | "don't"
                | "isn't"
                | "aren't"
                | "wasn't"
                | "weren't"
                | "hasn't"
                | "haven't"
                | "hadn't"
                | "mustn't"
                | "needn't"
                | "shan't"
                | "mightn't"
                | "without"
                | "lack"
                | "lacks"
                | "lacked"
                | "lacking"
                | "absent"
        ) {
            return Polarity::Negated;
        }

        if matches!(w, "failed" | "fails" | "fail" | "unable" | "refused" | "refuses")
            && next == "to"
        {
            return Polarity::Negated;
        }

        // Handle "false" when used as a truth predicate ("is false", "statement is false").
        if w == "false" && matches!(prev, "is" | "are" | "was" | "were" | "be") {
            return Polarity::Negated;
        }
    }

    Polarity::Affirmative
}

/// Validates `claim.negated` against the linguistic polarity cues in `claim.claim_text`.
pub fn validate_claim_polarity_flag(claim: &ExtractedClaim) -> Result<Polarity, String> {
    let flag_polarity = if claim.negated {
        Polarity::Negated
    } else {
        Polarity::Affirmative
    };
    let text_polarity = detect_linguistic_polarity(&claim.claim_text);
    if flag_polarity != text_polarity {
        return Err(format!(
            "claim.negated ({}) contradicts linguistic polarity ({:?}) in '{}'",
            claim.negated, text_polarity, claim.claim_text
        ));
    }
    Ok(flag_polarity)
}

/// Checks whether the claim's polarity flips relative to matching sentences in `retrieved` evidence.
pub fn check_evidence_polarity_consistency(
    claim: &ExtractedClaim,
    retrieved: &[RetrievedEvidence],
) -> Result<(), String> {
    let claim_polarity = if claim.negated {
        Polarity::Negated
    } else {
        detect_linguistic_polarity(&claim.claim_text)
    };
    let claim_tokens = extract_polarity_match_tokens(claim);
    if claim_tokens.is_empty() {
        return Ok(());
    }
    let claim_quantities: Vec<CanonicalQuantity> = claim
        .numbers_units
        .iter()
        .filter_map(|s| parse_quantity(s))
        .collect();
    let claim_dates: Vec<CanonicalDateSpec> = claim
        .dates
        .iter()
        .filter_map(|s| parse_canonical_date(s))
        .collect();

    let min_overlap = if claim_tokens.len() <= 2 { 1 } else { 2 };
    let mut best_same_score = 0usize;
    let mut best_opp_score = 0usize;
    let mut opp_sentence: Option<String> = None;

    for ev in retrieved {
        for sentence in split_sentences(&ev.text) {
            let sent_tokens = content_tokens(&sentence);
            let token_hits = claim_tokens
                .iter()
                .filter(|t| sent_tokens.contains(t.as_str()))
                .count();
            let sent_quants = extract_quantities_from_text(&sentence);
            let quant_hits = claim_quantities
                .iter()
                .filter(|cq| sent_quants.iter().any(|sq| quantities_match(cq, sq)))
                .count();
            let sent_dates = extract_dates_from_text(&sentence);
            let date_hits = claim_dates
                .iter()
                .filter(|cd| sent_dates.iter().any(|sd| dates_match(cd, sd)))
                .count();

            let total_hits = token_hits + quant_hits + date_hits;
            if token_hits < min_overlap && (quant_hits + date_hits == 0 || token_hits == 0) {
                continue;
            }

            let sent_polarity = detect_linguistic_polarity(&sentence);
            if sent_polarity == claim_polarity {
                best_same_score = best_same_score.max(total_hits);
            } else if total_hits > best_opp_score {
                best_opp_score = total_hits;
                opp_sentence = Some(sentence);
            }
        }
    }

    if best_opp_score > 0 && best_same_score == 0 {
        return Err(format!(
            "claim polarity ({claim_polarity:?}) contradicts cited evidence sentence: '{}'",
            opp_sentence.unwrap_or_default()
        ));
    }

    Ok(())
}

/// Cross-checks [`IndependentVerificationAnswer`] polarity against `claim.negated`,
/// `claim.question`, and `answer.rationale`.
pub fn check_qa_answer_polarity(
    claim: &ExtractedClaim,
    answer: &IndependentVerificationAnswer,
) -> Result<(), String> {
    if answer.contradicted || !answer.supported {
        return Ok(());
    }
    let claim_polarity = if claim.negated {
        Polarity::Negated
    } else {
        detect_linguistic_polarity(&claim.claim_text)
    };
    let question_polarity = detect_linguistic_polarity(&claim.question);
    let rationale_polarity = detect_linguistic_polarity(&answer.rationale);

    match (question_polarity, claim_polarity) {
        // Affirmative question ("Does BEATRICE have 16 GB?"): `supported: true` with affirmative
        // rationale confirms the positive proposition, contradicting a negated claim.
        (Polarity::Affirmative, Polarity::Negated) => {
            if rationale_polarity == Polarity::Affirmative {
                return Err(format!(
                    "independent QA affirmed positive question '{}' while claim is negated",
                    claim.question
                ));
            }
        }
        // Affirmative question + affirmative claim: negative rationale indicates polarity flip.
        (Polarity::Affirmative, Polarity::Affirmative) => {
            if rationale_polarity == Polarity::Negated {
                return Err(format!(
                    "independent QA rationale '{}' expresses negation contradicting affirmative claim",
                    answer.rationale
                ));
            }
        }
        // Negated question ("Is it true X does not have Y?") + affirmative claim: negative rationale
        // contradicts the affirmative claim.
        (Polarity::Negated, Polarity::Affirmative) => {
            if rationale_polarity == Polarity::Negated {
                return Err(format!(
                    "independent QA confirmed negative proposition '{}' against affirmative claim",
                    answer.rationale
                ));
            }
        }
        (Polarity::Negated, Polarity::Negated) => {}
    }
    Ok(())
}

fn extract_polarity_match_tokens(claim: &ExtractedClaim) -> HashSet<String> {
    let mut set = content_tokens(&claim.claim_text);
    for ent in &claim.entities {
        set.extend(content_tokens(ent));
    }
    set
}

fn content_tokens(text: &str) -> HashSet<String> {
    const STOPWORDS: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "had", "was",
        "were", "are", "not", "does", "did", "can", "will", "been", "being", "into", "onto",
        "about", "what", "which", "when", "where", "who", "how", "there", "their", "they",
        "them", "its", "also", "than", "then", "only", "just", "very", "more", "most",
        "such", "some", "any", "all", "each", "nor", "neither", "never", "without", "cannot",
        "doesn", "didn", "isn", "aren", "wasn", "weren", "hasn", "haven", "hadn", "won",
        "wouldn", "shouldn", "couldn", "mustn", "installed", "reported", "stated",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2 && !STOPWORDS.contains(w))
        .map(|w| w.to_string())
        .collect()
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let is_boundary = match b {
            b'\n' | b';' | b'!' | b'?' => true,
            b'.' => i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace(),
            _ => false,
        };
        if is_boundary {
            let seg = text[start..i].trim();
            if !seg.is_empty() {
                out.push(seg.to_string());
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < text.len() {
        let seg = text[start..].trim();
        if !seg.is_empty() {
            out.push(seg.to_string());
        }
    }
    out
}

// ============================================================================
// Structured Operational Claim Parsing: (action, tense, target)
// ============================================================================

/// Parses structured operational claims `(action, tense, target)` from `text`.
///
/// Distinguishes completed past-tense assertions (e.g. `"I saved config.toml"`,
/// `"All tests passed"`, `"service-api has been deployed"`) from future/planned,
/// hypothetical/conditional, and negated statements.
pub fn parse_operational_claims(text: &str) -> Vec<ParsedOperationalClaim> {
    let mut out = Vec::new();
    for sentence in split_sentences(text) {
        for clause in split_operational_clauses(&sentence) {
            if let Some(parsed) = parse_operational_clause(&clause) {
                out.push(parsed);
            }
        }
    }
    out
}

/// Returns `true` iff `text` contains at least one completed/past operational claim.
pub fn contains_operational_claim(text: &str) -> bool {
    parse_operational_claims(text)
        .into_iter()
        .any(|c| c.tense == OperationalTense::PastCompleted)
}

fn split_operational_clauses(sentence: &str) -> Vec<String> {
    // Split on common clause separators (", and ", ", then ", ", but ") without breaking
    // paths or filenames.
    let lower = sentence.to_lowercase();
    let mut splits = Vec::new();
    let mut start = 0usize;
    for sep in [", and ", ", then ", ", but "] {
        let mut search = 0usize;
        while let Some(pos) = lower[search..].find(sep) {
            let abs = search + pos;
            splits.push((abs, abs + sep.len()));
            search = abs + sep.len();
        }
    }
    splits.sort_by_key(|&(s, _)| s);
    let mut out = Vec::new();
    for (s, e) in splits {
        if s >= start {
            let seg = sentence[start..s].trim();
            if !seg.is_empty() {
                out.push(seg.to_string());
            }
            start = e;
        }
    }
    let tail = sentence[start..].trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerbForm {
    PastOrParticiple,
    BaseOrPresent,
}

fn classify_operational_verb(word: &str) -> Option<(&'static str, VerbForm)> {
    match word {
        "saved" => Some(("save", VerbForm::PastOrParticiple)),
        "save" | "saving" => Some(("save", VerbForm::BaseOrPresent)),

        "wrote" | "written" => Some(("write", VerbForm::PastOrParticiple)),
        "write" | "writing" => Some(("write", VerbForm::BaseOrPresent)),

        "sent" | "emailed" | "messaged" | "posted" | "uploaded" => {
            Some(("send", VerbForm::PastOrParticiple))
        }
        "send" | "sending" | "email" | "upload" => Some(("send", VerbForm::BaseOrPresent)),

        "deleted" | "removed" | "erased" | "purged" | "dropped" => {
            Some(("delete", VerbForm::PastOrParticiple))
        }
        "delete" | "deleting" | "remove" | "removing" | "erase" | "purge" => {
            Some(("delete", VerbForm::BaseOrPresent))
        }

        "deployed" | "released" | "published" | "shipped" => {
            Some(("deploy", VerbForm::PastOrParticiple))
        }
        "deploy" | "deploying" | "release" | "publish" => {
            Some(("deploy", VerbForm::BaseOrPresent))
        }

        "tested" => Some(("test", VerbForm::PastOrParticiple)),
        "test" | "testing" => Some(("test", VerbForm::BaseOrPresent)),
        "passed" => Some(("test", VerbForm::PastOrParticiple)),
        "pass" => Some(("test", VerbForm::BaseOrPresent)),

        "created" | "generated" => Some(("create", VerbForm::PastOrParticiple)),
        "create" | "creating" | "generate" => Some(("create", VerbForm::BaseOrPresent)),

        "updated" | "modified" | "edited" | "patched" => {
            Some(("update", VerbForm::PastOrParticiple))
        }
        "update" | "updating" | "modify" | "edit" | "patch" => {
            Some(("update", VerbForm::BaseOrPresent))
        }

        "completed" | "finished" | "executed" | "committed" => {
            Some(("complete", VerbForm::PastOrParticiple))
        }
        "complete" | "finish" | "execute" | "commit" => {
            Some(("complete", VerbForm::BaseOrPresent))
        }
        "ran" => Some(("complete", VerbForm::PastOrParticiple)),
        "run" => Some(("complete", VerbForm::BaseOrPresent)),

        _ => None,
    }
}

fn canonicalize_action(action: &str) -> &'static str {
    let lower = action.trim().to_ascii_lowercase();
    if let Some((canon, _)) = classify_operational_verb(&lower) {
        return canon;
    }
    match lower.as_str() {
        "save" => "save",
        "write" => "write",
        "send" => "send",
        "delete" => "delete",
        "deploy" => "deploy",
        "test" => "test",
        "create" => "create",
        "update" => "update",
        "complete" => "complete",
        _ => "",
    }
}

fn parse_operational_clause(clause: &str) -> Option<ParsedOperationalClaim> {
    let raw_tokens: Vec<&str> = clause.split_whitespace().collect();
    if raw_tokens.is_empty() {
        return None;
    }
    let clean_lower: Vec<String> = raw_tokens
        .iter()
        .map(|t| {
            t.trim_matches(|c: char| {
                matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '\'' | '`' | '(' | ')')
            })
            .to_ascii_lowercase()
        })
        .collect();

    // Find an operational verb in the clause.
    let mut verb_hit: Option<(usize, &'static str, VerbForm)> = None;
    for (idx, tok) in clean_lower.iter().enumerate() {
        if let Some((canon, form)) = classify_operational_verb(tok) {
            // "pass" / "passed" only counts as operational test result when paired with test/suite/check/build/ci.
            if (tok == "passed" || tok == "pass")
                && !clean_lower.iter().any(|w| {
                    matches!(
                        w.as_str(),
                        "test" | "tests" | "testing" | "suite" | "check" | "checks" | "ci" | "build"
                    )
                })
            {
                continue;
            }
            // "ran" / "run" only counts when paired with test/tests/command/script/task/build/check/migration.
            if (tok == "ran" || tok == "run")
                && !clean_lower.iter().any(|w| {
                    matches!(
                        w.as_str(),
                        "test"
                            | "tests"
                            | "suite"
                            | "command"
                            | "script"
                            | "task"
                            | "build"
                            | "check"
                            | "checks"
                            | "job"
                            | "migration"
                    )
                })
            {
                continue;
            }
            verb_hit = Some((idx, canon, form));
            break;
        }
    }

    let (verb_idx, action, verb_form) = verb_hit?;

    // Check grammatical context: ensure we only treat agent/system/passive operational
    // assertions as operational claims (e.g. avoid "Shakespeare wrote Hamlet").
    let has_agent_subject = clean_lower[..verb_idx].iter().any(|w| {
        matches!(
            w.as_str(),
            "i" | "i've" | "i'm" | "i'll" | "i'd" | "we" | "we've" | "we're" | "we'll" | "clara"
        )
    });
    let has_passive_aux = (0..verb_idx).any(|j| {
        matches!(
            clean_lower[j].as_str(),
            "was" | "were" | "been" | "is" | "are" | "successfully" | "already"
        )
    });
    let starts_with_verb = verb_idx == 0;
    let is_test_result_phrase = action == "test"
        && clean_lower
            .iter()
            .any(|w| matches!(w.as_str(), "test" | "tests" | "suite" | "checks"));

    // Determine tense/modality.
    let is_question = clause.trim_end().ends_with('?')
        || clean_lower
            .first()
            .map_or(false, |w| matches!(w.as_str(), "would" | "could" | "should" | "can" | "did"));
    let has_conditional_or_modal = is_question
        || clean_lower.iter().any(|w| {
            matches!(
                w.as_str(),
                "if" | "would"
                    | "could"
                    | "should"
                    | "might"
                    | "may"
                    | "suppose"
                    | "assuming"
                    | "whether"
                    | "can"
                    | "please"
            )
        });
    let has_future_marker = clean_lower.iter().any(|w| {
        matches!(
            w.as_str(),
            "will" | "shall" | "gonna" | "i'll" | "we'll" | "next"
        )
    }) || (0..clean_lower.len().saturating_sub(1)).any(|j| {
        matches!(
            (clean_lower[j].as_str(), clean_lower[j + 1].as_str()),
            ("going", "to")
                | ("plan", "to")
                | ("planning", "to")
                | ("about", "to")
                | ("intend", "to")
                | ("yet", "to")
        )
    });
    let has_negation = detect_linguistic_polarity(clause) == Polarity::Negated
        || clean_lower.iter().any(|w| w == "yet");

    let tense = if has_negation {
        OperationalTense::Negated
    } else if has_conditional_or_modal {
        OperationalTense::HypotheticalOrConditional
    } else if has_future_marker {
        OperationalTense::FutureOrPlanned
    } else if verb_form == VerbForm::PastOrParticiple
        || (is_test_result_phrase && clean_lower[verb_idx] == "pass")
    {
        if !(has_agent_subject || has_passive_aux || starts_with_verb || is_test_result_phrase) {
            return None;
        }
        OperationalTense::PastCompleted
    } else {
        // Bare present/base verb without future/modal/negation (e.g., "save the file" imperative).
        return None;
    };

    // Extract target identifier (prefer explicit file/path/email/backticked target).
    let target = extract_operational_target(&raw_tokens, &clean_lower, verb_idx, action);

    Some(ParsedOperationalClaim {
        action: action.to_string(),
        tense,
        target,
        raw_span: clause.trim().to_string(),
    })
}

fn extract_operational_target(
    raw_tokens: &[&str],
    clean_lower: &[String],
    verb_idx: usize,
    action: &str,
) -> Option<String> {
    let strip_wrapper = |s: &str| -> String {
        s.trim_matches(|c: char| {
            matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | '"' | '\'' | '`' | '(' | ')')
        })
        .to_string()
    };

    let is_rich_identifier = |raw: &str, clean: &str| -> bool {
        raw.starts_with('`')
            || raw.starts_with('"')
            || raw.starts_with('\'')
            || clean.contains('/')
            || clean.contains('\\')
            || clean.contains('@')
            || clean.contains("://")
            || (clean.contains('.')
                && !clean.ends_with('.')
                && clean.split('.').last().map_or(false, |ext| {
                    !ext.is_empty() && ext.len() <= 6 && ext.chars().all(|c| c.is_ascii_alphanumeric())
                }))
            || clean.contains('_')
            || clean.contains('-')
    };

    // 1. Prefer rich target identifier after the verb (e.g. "wrote the report to out.md").
    for idx in (verb_idx + 1)..raw_tokens.len() {
        let stripped = strip_wrapper(raw_tokens[idx]);
        if stripped.is_empty() {
            continue;
        }
        if is_rich_identifier(raw_tokens[idx], &stripped.to_ascii_lowercase()) {
            return Some(stripped);
        }
    }

    // 2. Check rich identifier before the verb for passive voice ("config.toml has been saved").
    for idx in 0..verb_idx {
        let stripped = strip_wrapper(raw_tokens[idx]);
        if stripped.is_empty() {
            continue;
        }
        if is_rich_identifier(raw_tokens[idx], &stripped.to_ascii_lowercase()) {
            return Some(stripped);
        }
    }

    // 3. Fallback to first meaningful noun token after the verb, then before the verb.
    let is_skip_word = |w: &str| -> bool {
        matches!(
            w,
            "the"
                | "a"
                | "an"
                | "this"
                | "that"
                | "these"
                | "those"
                | "my"
                | "our"
                | "your"
                | "all"
                | "some"
                | "to"
                | "into"
                | "for"
                | "on"
                | "at"
                | "from"
                | "in"
                | "with"
                | "by"
                | "of"
                | "successfully"
                | "already"
                | "just"
                | "now"
                | "completely"
                | "has"
                | "have"
                | "had"
                | "been"
                | "was"
                | "were"
                | "is"
                | "are"
                | "not"
                | "never"
                | "will"
                | "would"
                | "could"
                | "should"
                | "can"
                | "i"
                | "we"
                | "you"
                | "me"
                | "it"
                | "they"
                | "them"
                | "yet"
                | "next"
        )
    };

    for idx in (verb_idx + 1)..raw_tokens.len() {
        let w = clean_lower[idx].as_str();
        if !w.is_empty() && !is_skip_word(w) {
            return Some(strip_wrapper(raw_tokens[idx]));
        }
    }

    for idx in (0..verb_idx).rev() {
        let w = clean_lower[idx].as_str();
        if !w.is_empty() && !is_skip_word(w) {
            return Some(strip_wrapper(raw_tokens[idx]));
        }
    }

    if action == "test" {
        return Some("tests".to_string());
    }
    None
}

fn normalize_target_token(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '`' | '"' | '\''))
        .to_ascii_lowercase()
}

// ============================================================================
// Chain-of-Verification Gate
// ============================================================================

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
        if !Self::should_run_full_cove(
            mode,
            has_doc_evidence,
            user_query,
            candidate_answer,
            is_nvsr_fiction,
        ) {
            let completed_ops: Vec<ParsedOperationalClaim> =
                parse_operational_claims(candidate_answer)
                    .into_iter()
                    .filter(|op| op.tense == OperationalTense::PastCompleted)
                    .collect();
            let mut op_checks = Vec::new();
            for op in &completed_ops {
                let verdict = OperationalTruthGuard::check_parsed_claim(
                    request_id,
                    op,
                    operational_evidence,
                );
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

        let completed_ops: Vec<ParsedOperationalClaim> =
            parse_operational_claims(candidate_answer)
                .into_iter()
                .filter(|op| op.tense == OperationalTense::PastCompleted)
                .collect();
        if !completed_ops.is_empty() && !claims.iter().any(|c| c.operational_target.is_some()) {
            for op in completed_ops {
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

        // Step 7: Bounded repair if needed (at most max_repair_attempts, default 1).
        let mut final_answer = candidate_answer.to_string();
        let mut repair_attempts_used = 0usize;
        let has_problem = results.iter().any(|r| {
            matches!(
                r.verdict,
                ClaimVerdict::Contradicted
                    | ClaimVerdict::InsufficientEvidence
                    | ClaimVerdict::NotChecked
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
        let parsed_ops = parse_operational_claims(&claim.claim_text);
        let verdict = if let Some(mut op) = parsed_ops
            .iter()
            .find(|c| c.tense == OperationalTense::PastCompleted)
            .cloned()
            .or_else(|| parsed_ops.into_iter().next())
        {
            if !target.is_empty() {
                op.target = Some(target.clone());
            }
            OperationalTruthGuard::check_parsed_claim(request_id, &op, operational_evidence)
        } else {
            OperationalTruthGuard::check_claim(request_id, target, operational_evidence)
        };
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
                    limitations: format!(
                        "cited source '{cited_id}' not found in authoritative store"
                    ),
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

    // Check deterministic cache keyed by claim + polarity + source revisions + verifier/config revision.
    let cache_key = compute_cache_key(claim, &evidence_refs, config_revision);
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

    // Deterministic polarity consistency validation on claim.negated vs claim_text.
    if let Err(reason) = validate_claim_polarity_flag(claim) {
        return Ok(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict: ClaimVerdict::Contradicted,
            evidence_refs,
            method: "deterministic_polarity_consistency_check".into(),
            scope: "claim_polarity".into(),
            limitations: reason,
            cached: false,
        });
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

    // Deterministic structured quantity + unit check against retrieved evidence.
    let combined_text = retrieved
        .iter()
        .map(|e| e.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let combined_lower = combined_text.to_lowercase();
    let evidence_quantities: Vec<CanonicalQuantity> = retrieved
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
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs,
                method: "deterministic_number_unit_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!(
                    "claimed value '{num_unit}' absent or contradicted in retrieved sources"
                ),
                cached: false,
            });
        }
    }

    // Deterministic structured ISO-8601 & calendar date check against retrieved evidence.
    let evidence_dates: Vec<CanonicalDate> = retrieved
        .iter()
        .flat_map(|e| extract_dates_from_text(&e.text))
        .collect();

    for date in &claim.dates {
        let matched = if let Some(date_spec) = parse_canonical_date(date) {
            evidence_dates
                .iter()
                .any(|ev_d| dates_match(&date_spec, ev_d))
        } else {
            combined_lower.contains(&date.to_lowercase())
        };
        if !matched {
            return Ok(ClaimCheckResult {
                claim_text: claim.claim_text.clone(),
                question: claim.question.clone(),
                verdict: ClaimVerdict::Contradicted,
                evidence_refs,
                method: "deterministic_date_check".into(),
                scope: "library_and_memory".into(),
                limitations: format!(
                    "claimed date '{date}' absent or contradicted in retrieved sources"
                ),
                cached: false,
            });
        }
    }

    // Deterministic polarity check against matching retrieved evidence sentences.
    if let Err(reason) = check_evidence_polarity_consistency(claim, &retrieved) {
        return Ok(ClaimCheckResult {
            claim_text: claim.claim_text.clone(),
            question: claim.question.clone(),
            verdict: ClaimVerdict::Contradicted,
            evidence_refs,
            method: "deterministic_evidence_polarity_check".into(),
            scope: "library_and_memory".into(),
            limitations: reason,
            cached: false,
        });
    }

    // Fresh independent model verification (question + attributed evidence ONLY).
    *model_calls_used += 1;
    let mut extra_limitation: Option<String> = None;
    let verdict = match model_client.verify_question_independently(&claim.question, &retrieved) {
        Ok(ans) => {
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
        Err(_) => ClaimVerdict::InsufficientEvidence,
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

fn compute_cache_key(claim: &ExtractedClaim, refs: &[EvidenceRef], config_rev: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(claim.claim_text.as_bytes());
    hasher.update([0]);
    hasher.update([u8::from(claim.negated)]);
    for n in &claim.numbers_units {
        hasher.update([0]);
        hasher.update(n.as_bytes());
    }
    for d in &claim.dates {
        hasher.update([0]);
        hasher.update(d.as_bytes());
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use crate::config::VerificationSettings;
    use crate::embeddings::LexicalOnlyProvider;
    use crate::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};

    struct TestQaClient {
        claims: Vec<ExtractedClaim>,
        qa_answers: Mutex<VecDeque<IndependentVerificationAnswer>>,
    }

    impl VerificationModelClient for TestQaClient {
        fn extract_claims(&self, _: &str) -> Result<Vec<ExtractedClaim>, String> {
            Ok(self.claims.clone())
        }

        fn verify_question_independently(
            &self,
            _: &str,
            _: &[RetrievedEvidence],
        ) -> Result<IndependentVerificationAnswer, String> {
            Ok(self
                .qa_answers
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(IndependentVerificationAnswer {
                    supported: true,
                    contradicted: false,
                    rationale: "Confirmed".into(),
                }))
        }

        fn revise_answer(&self, _: &str, _: &[ClaimCheckResult]) -> Result<String, String> {
            Ok("Withheld unverified claim.".into())
        }
    }

    fn seed_fact(store: &mut SoulStore, id: &str, source_id: &str, text: &str) {
        let rec = MemoryRecord {
            id: id.into(),
            source_kind: SourceKind::UserAssertion,
            source_id: source_id.into(),
            source_revision: "1".into(),
            content_hash: MemoryRecord::compute_content_hash(text),
            scope: MemoryScope::Personal,
            observed_at: 100,
            valid_from: 100,
            valid_until: None,
            verification_status: "verified".into(),
            superseded_by: None,
            confidence_hint: 0.95,
            visibility: "visible".into(),
            text_content: text.into(),
            unavailable_at_source: false,
        };
        LongTermMemory::upsert_item(store, &rec, 64, false).unwrap();
    }

    #[test]
    fn quantity_normalization_matches_equivalent_units_and_rejects_mismatches() {
        // Storage: 16384 MB == 16 GB == 16 GiB == 16777216 KiB
        let q_mb = parse_quantity("16384 MB").unwrap();
        let q_gb = parse_quantity("16 GB").unwrap();
        let q_gib = parse_quantity("16 GiB").unwrap();
        let q_kib = parse_quantity("16,777,216 KiB").unwrap();
        let q_tb = parse_quantity("0.015625 TB").unwrap();
        let q_b = parse_quantity("17179869184 B").unwrap();
        assert!(quantities_match(&q_mb, &q_gb));
        assert!(quantities_match(&q_gb, &q_gib));
        assert!(quantities_match(&q_gb, &q_kib));
        assert!(quantities_match(&q_gb, &q_tb));
        assert!(quantities_match(&q_gb, &q_b));

        let q_wrong_gb = parse_quantity("24 GB").unwrap();
        assert!(!quantities_match(&q_mb, &q_wrong_gb));

        // Time: 1.5 s == 1500 ms == 1500000 us == 0.025 min
        let t_s = parse_quantity("1.5 s").unwrap();
        let t_ms = parse_quantity("1500 ms").unwrap();
        let t_us = parse_quantity("1500000 µs").unwrap();
        let t_ns = parse_quantity("1500000000 ns").unwrap();
        let t_min = parse_quantity("0.025 min").unwrap();
        let t_h = parse_quantity("0.5 h").unwrap();
        let t_30m = parse_quantity("30 min").unwrap();
        assert!(quantities_match(&t_s, &t_ms));
        assert!(quantities_match(&t_s, &t_us));
        assert!(quantities_match(&t_s, &t_ns));
        assert!(quantities_match(&t_s, &t_min));
        assert!(quantities_match(&t_h, &t_30m));
        assert!(!quantities_match(&t_s, &t_30m));

        // Frequency: 2.4 GHz == 2400 MHz == 2400000 kHz
        let f_ghz = parse_quantity("2.4 GHz").unwrap();
        let f_mhz = parse_quantity("2400 MHz").unwrap();
        let f_khz = parse_quantity("2400000 kHz").unwrap();
        let f_hz = parse_quantity("2400000000 Hz").unwrap();
        assert!(quantities_match(&f_ghz, &f_mhz));
        assert!(quantities_match(&f_ghz, &f_khz));
        assert!(quantities_match(&f_ghz, &f_hz));
        assert!(!quantities_match(&f_ghz, &parse_quantity("3.6 GHz").unwrap()));

        // Percentages and dimensionless counts (must not cross-match storage/time)
        let pct_a = parse_quantity("99.5%").unwrap();
        let pct_b = parse_quantity("99.50 percent").unwrap();
        let bare = parse_quantity("99.5").unwrap();
        assert!(quantities_match(&pct_a, &pct_b));
        assert!(!quantities_match(&pct_a, &bare));
        assert!(quantities_match(
            &parse_quantity("1,024").unwrap(),
            &parse_quantity("1024.0").unwrap()
        ));

        // Text extraction avoids dates like 2026-03-15 polluting counts
        let extracted = extract_quantities_from_text(
            "GPU has 16384 MB VRAM at 2.4 GHz, latency 1500 ms, uptime 99.5%, 32 cores on 2026-03-15.",
        );
        assert!(extracted.iter().any(|q| quantities_match(q, &q_gb)));
        assert!(extracted.iter().any(|q| quantities_match(q, &f_mhz)));
        assert!(extracted.iter().any(|q| quantities_match(q, &t_s)));
        assert!(extracted.iter().any(|q| quantities_match(q, &pct_b)));
        assert!(extracted
            .iter()
            .any(|q| quantities_match(q, &parse_quantity("32").unwrap())));
        assert!(!extracted
            .iter()
            .any(|q| quantities_match(q, &parse_quantity("2026").unwrap())));
    }

    #[test]
    fn verify_turn_accepts_unit_equivalent_quantities_end_to_end() {
        let mut store = SoulStore::open_in_memory().unwrap();
        seed_fact(
            &mut store,
            "m_unit",
            "hw_spec",
            "Workstation GPU has 16384 MB VRAM and clock 2400 MHz with 1500 ms init time.",
        );
        let lex = LexicalOnlyProvider::new("test", "chk");
        let mut settings = VerificationSettings::default();
        settings.mode = "strict".into();

        let client = TestQaClient {
            claims: vec![ExtractedClaim {
                claim_text: "Workstation GPU has 16 GB VRAM at 2.4 GHz and 1.5 s init time".into(),
                question: "Does the workstation GPU have 16 GB VRAM at 2.4 GHz and 1.5 s init?"
                    .into(),
                entities: vec!["Workstation".into(), "GPU".into()],
                numbers_units: vec!["16 GB".into(), "2.4 GHz".into(), "1.5 s".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("hw_spec".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            }],
            qa_answers: Mutex::new(VecDeque::new()),
        };

        let out = CoVeVerifier::verify_turn(
            &store,
            &lex,
            None,
            &client,
            &settings,
            &RetrievalFilter::default(),
            "t_unit",
            "r_unit",
            "cfg",
            "Specs?",
            "Workstation GPU has 16 GB VRAM at 2.4 GHz and 1.5 s init.",
            true,
            false,
            &[],
        )
        .unwrap();
        assert_eq!(out.report.overall_status, "supported_by_cited_evidence");
        assert!(!out.draft_rejected);
    }

    #[test]
    fn canonical_date_extraction_and_comparison() {
        let iso = parse_canonical_date("2026-03-15").unwrap();
        let slash = parse_canonical_date("2026/03/15").unwrap();
        let us = parse_canonical_date("March 15, 2026").unwrap();
        let eu = parse_canonical_date("15 Mar 2026").unwrap();
        assert_eq!(iso, slash);
        assert_eq!(iso, us);
        assert_eq!(iso, eu);

        // Invalid calendar dates rejected
        assert!(parse_canonical_date("2026-02-29").is_none());
        assert!(parse_canonical_date("2024-02-29").is_some()); // leap year
        assert!(parse_canonical_date("2026-13-01").is_none());

        let ev_dates =
            extract_dates_from_text("Deployed on March 15, 2026 (ISO 2026-03-15) and retired 01 Apr 2026.");
        assert!(ev_dates.iter().any(|d| dates_match(&iso, d)));
        assert!(!ev_dates
            .iter()
            .any(|d| dates_match(&parse_canonical_date("2026-03-16").unwrap(), d)));

        // End-to-end date normalization in verify_turn
        let mut store = SoulStore::open_in_memory().unwrap();
        seed_fact(
            &mut store,
            "m_date",
            "release_log",
            "Release v2 shipped on March 15, 2026.",
        );
        let lex = LexicalOnlyProvider::new("test", "chk");
        let mut settings = VerificationSettings::default();
        settings.mode = "strict".into();

        let client_ok = TestQaClient {
            claims: vec![ExtractedClaim {
                claim_text: "Release v2 shipped on 15 Mar 2026".into(),
                question: "When did Release v2 ship?".into(),
                entities: vec!["Release".into()],
                numbers_units: vec![],
                dates: vec!["2026-03-15".into()],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("release_log".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            }],
            qa_answers: Mutex::new(VecDeque::new()),
        };
        let ok_res = CoVeVerifier::verify_turn(
            &store,
            &lex,
            None,
            &client_ok,
            &settings,
            &RetrievalFilter::default(),
            "t_date_ok",
            "r_date_ok",
            "cfg",
            "Release date?",
            "Release v2 shipped on 15 Mar 2026.",
            true,
            false,
            &[],
        )
        .unwrap();
        assert_eq!(ok_res.report.overall_status, "supported_by_cited_evidence");

        let client_bad = TestQaClient {
            claims: vec![ExtractedClaim {
                claim_text: "Release v2 shipped on 2026-03-16".into(),
                question: "When did Release v2 ship?".into(),
                entities: vec!["Release".into()],
                numbers_units: vec![],
                dates: vec!["2026-03-16".into()],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("release_log".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            }],
            qa_answers: Mutex::new(VecDeque::new()),
        };
        let bad_res = CoVeVerifier::verify_turn(
            &store,
            &lex,
            None,
            &client_bad,
            &settings,
            &RetrievalFilter::default(),
            "t_date_bad",
            "r_date_bad",
            "cfg",
            "Release date?",
            "Release v2 shipped on 2026-03-16.",
            true,
            false,
            &[],
        )
        .unwrap();
        assert!(bad_res.draft_rejected);
        assert_eq!(bad_res.report.claims[0].verdict, ClaimVerdict::Contradicted);
        assert_eq!(bad_res.report.claims[0].method, "deterministic_date_check");
    }

    #[test]
    fn negation_and_polarity_consistency_rejects_flips_and_mismatches() {
        let mut store = SoulStore::open_in_memory().unwrap();
        seed_fact(
            &mut store,
            "m_pol",
            "gpu_doc",
            "BEATRICE has an RTX 5060 Ti 16 GB VRAM installed.",
        );
        let lex = LexicalOnlyProvider::new("test", "chk");
        let mut settings = VerificationSettings::default();
        settings.mode = "strict".into();

        // 1. Mismatch between claim.negated and claim_text linguistic polarity -> rejected
        let client_flag_mismatch = TestQaClient {
            claims: vec![ExtractedClaim {
                claim_text: "BEATRICE does not have 16 GB VRAM".into(),
                question: "Does BEATRICE have 16 GB VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: false, // contradicts "does not"
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            }],
            qa_answers: Mutex::new(VecDeque::new()),
        };
        let res_mismatch = CoVeVerifier::verify_turn(
            &store,
            &lex,
            None,
            &client_flag_mismatch,
            &settings,
            &RetrievalFilter::default(),
            "t_pol_1",
            "r_pol_1",
            "cfg",
            "GPU?",
            "BEATRICE does not have 16 GB VRAM.",
            true,
            false,
            &[],
        )
        .unwrap();
        assert!(res_mismatch.draft_rejected);
        assert_eq!(
            res_mismatch.report.claims[0].verdict,
            ClaimVerdict::Contradicted
        );
        assert_eq!(
            res_mismatch.report.claims[0].method,
            "deterministic_polarity_consistency_check"
        );

        // 2. Properly flagged negated claim ("negated: true") flipped against affirmative evidence -> rejected
        let client_flipped_ev = TestQaClient {
            claims: vec![ExtractedClaim {
                claim_text: "BEATRICE does not have 16 GB VRAM".into(),
                question: "Does BEATRICE have 16 GB VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: true,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            }],
            qa_answers: Mutex::new(VecDeque::new()),
        };
        let res_flipped = CoVeVerifier::verify_turn(
            &store,
            &lex,
            None,
            &client_flipped_ev,
            &settings,
            &RetrievalFilter::default(),
            "t_pol_2",
            "r_pol_2",
            "cfg",
            "GPU?",
            "BEATRICE does not have 16 GB VRAM.",
            true,
            false,
            &[],
        )
        .unwrap();
        assert!(res_flipped.draft_rejected);
        assert_eq!(res_flipped.report.claims[0].verdict, ClaimVerdict::Contradicted);
        assert_eq!(
            res_flipped.report.claims[0].method,
            "deterministic_evidence_polarity_check"
        );

        // 3. Direct check of QA answer polarity flip (e.g., when QA answers positive question with
        // supported=true while claim is negated)
        let qa_flip_claim = ExtractedClaim {
            claim_text: "The service is not enabled".into(),
            question: "Is the service enabled?".into(),
            entities: vec![],
            numbers_units: vec![],
            dates: vec![],
            negated: true,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: None,
        };
        let qa_ans = IndependentVerificationAnswer {
            supported: true,
            contradicted: false,
            rationale: "Yes, the service is enabled.".into(),
        };
        assert!(check_qa_answer_polarity(&qa_flip_claim, &qa_ans).is_err());

        // 4. Matching negative claim + negative evidence passes polarity checks
        let neg_claim = ExtractedClaim {
            claim_text: "BEATRICE does not support ECC memory".into(),
            question: "Does BEATRICE support ECC memory?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec![],
            dates: vec![],
            negated: true,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: None,
        };
        let neg_ev = vec![RetrievedEvidence {
            record_kind: "memory".into(),
            id: "mem_ecc".into(),
            source_id: "gpu_doc".into(),
            source_revision: "1".into(),
            locator: "line:1".into(),
            scope: "personal".into(),
            verification_status: "verified".into(),
            text: "BEATRICE does not support ECC memory.".into(),
            rrf_score: 1.0,
            lexical_rank: Some(1),
            vector_rank: None,
        }];
        assert!(validate_claim_polarity_flag(&neg_claim).is_ok());
        assert!(check_evidence_polarity_consistency(&neg_claim, &neg_ev).is_ok());
    }

    #[test]
    fn structured_operational_claim_parsing_and_guard() {
        // Past completed claims extract (action, tense, target)
        let saved = parse_operational_claims("I saved config.toml successfully.");
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].action, "save");
        assert_eq!(saved[0].tense, OperationalTense::PastCompleted);
        assert_eq!(saved[0].target.as_deref(), Some("config.toml"));
        assert!(contains_operational_claim("I saved config.toml successfully."));

        let deployed = parse_operational_claims("billing-api has been deployed to prod.");
        assert_eq!(deployed.len(), 1);
        assert_eq!(deployed[0].action, "deploy");
        assert_eq!(deployed[0].tense, OperationalTense::PastCompleted);
        assert_eq!(deployed[0].target.as_deref(), Some("billing-api"));

        let deleted = parse_operational_claims("I deleted old_logs.tar.gz.");
        assert_eq!(deleted[0].action, "delete");
        assert_eq!(deleted[0].tense, OperationalTense::PastCompleted);
        assert_eq!(deleted[0].target.as_deref(), Some("old_logs.tar.gz"));

        let wrote = parse_operational_claims("I wrote the report to summary.md.");
        assert_eq!(wrote[0].action, "write");
        assert_eq!(wrote[0].tense, OperationalTense::PastCompleted);
        assert_eq!(wrote[0].target.as_deref(), Some("summary.md"));

        let tested = parse_operational_claims("All tests passed.");
        assert_eq!(tested[0].action, "test");
        assert_eq!(tested[0].tense, OperationalTense::PastCompleted);

        // Future, hypothetical, and negated forms do NOT trigger completed-operation guard
        let future = parse_operational_claims("I will save config.toml after confirmation.");
        assert_eq!(future[0].tense, OperationalTense::FutureOrPlanned);
        assert!(!contains_operational_claim(
            "I will save config.toml after confirmation."
        ));

        let hyp = parse_operational_claims("Would you like me to delete old_logs.tar.gz?");
        assert_eq!(hyp[0].tense, OperationalTense::HypotheticalOrConditional);
        assert!(!contains_operational_claim(
            "Would you like me to delete old_logs.tar.gz?"
        ));

        let neg = parse_operational_claims("I have not saved config.toml yet.");
        assert_eq!(neg[0].tense, OperationalTense::Negated);
        assert!(!contains_operational_claim("I have not saved config.toml yet."));

        // Non-operational third-person history does not falsely trigger
        assert!(!contains_operational_claim("Shakespeare wrote Hamlet in 1600."));

        // Guard checks action + target + current request_id
        let ev = vec![OperationalEvidence {
            request_id: "req_10".into(),
            target: "crates/clara-soul/config.toml".into(),
            attempt_id: "att_1".into(),
            action: "save".into(),
            succeeded: true,
            detail: "wrote config".into(),
            timestamp: 1000,
        }];
        assert_eq!(
            OperationalTruthGuard::check_parsed_claim("req_10", &saved[0], &ev),
            ClaimVerdict::Supported
        );
        // Wrong action ("delete" vs "save") -> InsufficientEvidence
        assert_eq!(
            OperationalTruthGuard::check_parsed_claim(
                "req_10",
                &ParsedOperationalClaim {
                    action: "delete".into(),
                    tense: OperationalTense::PastCompleted,
                    target: Some("config.toml".into()),
                    raw_span: "I deleted config.toml".into(),
                },
                &ev,
            ),
            ClaimVerdict::InsufficientEvidence
        );
        // Wrong request_id -> InsufficientEvidence
        assert_eq!(
            OperationalTruthGuard::check_parsed_claim("req_other", &saved[0], &ev),
            ClaimVerdict::InsufficientEvidence
        );
        // Negated claim contradicting successful evidence -> Contradicted
        assert_eq!(
            OperationalTruthGuard::check_parsed_claim("req_10", &neg[0], &ev),
            ClaimVerdict::Contradicted
        );
    }
}
