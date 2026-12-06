use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::retrieval::RetrievedEvidence;

use super::dates::{dates_match, extract_dates_from_text, parse_canonical_date, CanonicalDateSpec};
use super::quantities::{
    extract_quantities_from_text, parse_quantity, quantities_match, CanonicalQuantity,
};
use super::{ExtractedClaim, IndependentVerificationAnswer};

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
        (Polarity::Affirmative, Polarity::Negated) => {
            if rationale_polarity == Polarity::Affirmative {
                return Err(format!(
                    "independent QA affirmed positive question '{}' while claim is negated",
                    claim.question
                ));
            }
        }
        (Polarity::Affirmative, Polarity::Affirmative) => {
            if rationale_polarity == Polarity::Negated {
                return Err(format!(
                    "independent QA rationale '{}' expresses negation contradicting affirmative claim",
                    answer.rationale
                ));
            }
        }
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
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "had", "was", "were",
        "are", "not", "does", "did", "can", "will", "been", "being", "into", "onto", "about",
        "what", "which", "when", "where", "who", "how", "there", "their", "they", "them", "its",
        "also", "than", "then", "only", "just", "very", "more", "most", "such", "some", "any",
        "all", "each", "nor", "neither", "never", "without", "cannot", "doesn", "didn", "isn",
        "aren", "wasn", "weren", "hasn", "haven", "hadn", "won", "wouldn", "shouldn", "couldn",
        "mustn", "installed", "reported", "stated",
    ];
    text.to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 2 && !STOPWORDS.contains(w))
        .map(|w| w.to_string())
        .collect()
}

pub(super) fn split_sentences_with_terminator(text: &str) -> Vec<(String, bool)> {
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
                out.push((seg.to_string(), b == b'?'));
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < text.len() {
        let seg = text[start..].trim();
        if !seg.is_empty() {
            out.push((seg.to_string(), false));
        }
    }
    out
}

fn split_sentences(text: &str) -> Vec<String> {
    split_sentences_with_terminator(text)
        .into_iter()
        .map(|(s, _)| s)
        .collect()
}
