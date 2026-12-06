use super::operational_target::extract_operational_target;
use super::polarity::{detect_linguistic_polarity, split_sentences_with_terminator, Polarity};
use super::{OperationalTense, ParsedOperationalClaim};

/// Parses structured operational claims `(action, tense, target)` from `text`.
///
/// Distinguishes completed past-tense assertions (e.g. `"I saved config.toml"`,
/// `"All tests passed"`, `"service-api has been deployed"`) from future/planned,
/// hypothetical/conditional, and negated statements.
pub fn parse_operational_claims(text: &str) -> Vec<ParsedOperationalClaim> {
    let mut out = Vec::new();
    for (sentence, ends_with_question) in split_sentences_with_terminator(text) {
        for clause in split_operational_clauses(&sentence) {
            if let Some(parsed) = parse_operational_clause(&clause, ends_with_question) {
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
    let lower = sentence.to_ascii_lowercase();
    let mut splits = Vec::new();
    for sep in [", and ", ", then ", ", but "] {
        let mut search = 0usize;
        while let Some(pos) = lower[search..].find(sep) {
            let abs = search + pos;
            splits.push((abs, abs + sep.len()));
            search = abs + sep.len();
        }
    }
    for sep in [" and ", " then "] {
        let mut search = 0usize;
        while let Some(pos) = lower[search..].find(sep) {
            let abs = search + pos;
            if abs > 0 && lower.as_bytes()[abs - 1] == b',' {
                search = abs + sep.len();
                continue;
            }
            let rhs = lower[abs + sep.len()..].trim_start();
            let first_word = rhs
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'');
            let rhs_starts_clause = matches!(
                first_word,
                "i" | "i've" | "i'm" | "i'll" | "i'd" | "we" | "we've" | "we're" | "we'll" | "clara"
            ) || classify_operational_verb(first_word).is_some();
            if rhs_starts_clause {
                splits.push((abs, abs + sep.len()));
            }
            search = abs + sep.len();
        }
    }
    splits.sort_by_key(|&(s, _)| s);
    let mut out = Vec::new();
    let mut start = 0usize;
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

pub(super) fn canonicalize_action(action: &str) -> &'static str {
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

fn is_test_subject_word(w: &str) -> bool {
    matches!(
        w,
        "test" | "tests" | "testing" | "suite" | "check" | "checks" | "ci" | "build"
    )
}

fn is_execution_subject_word(w: &str) -> bool {
    matches!(
        w,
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
}

fn parse_operational_clause(
    clause: &str,
    sentence_is_question: bool,
) -> Option<ParsedOperationalClaim> {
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

    let mut verb_hit: Option<(usize, &'static str, VerbForm)> = None;
    for (idx, tok) in clean_lower.iter().enumerate() {
        if let Some((canon, form)) = classify_operational_verb(tok) {
            if (tok == "passed" || tok == "pass")
                && !clean_lower.iter().any(|w| is_test_subject_word(w))
            {
                continue;
            }
            if (tok == "ran" || tok == "run")
                && !clean_lower.iter().any(|w| is_execution_subject_word(w))
            {
                continue;
            }
            if form == VerbForm::PastOrParticiple {
                verb_hit = Some((idx, canon, form));
                break;
            }
            if verb_hit.is_none() {
                verb_hit = Some((idx, canon, form));
            }
        }
    }

    let (verb_idx, action, verb_form) = verb_hit?;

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
    let is_test_result_phrase =
        action == "test" && clean_lower.iter().any(|w| is_test_subject_word(w));
    let is_execution_result_phrase =
        action == "complete" && clean_lower.iter().any(|w| is_execution_subject_word(w));

    let is_month_may = |j: usize| -> bool {
        if clean_lower[j] != "may" {
            return false;
        }
        let raw_clean = raw_tokens[j].trim_matches(|c: char| !c.is_ascii_alphabetic());
        if raw_clean != "May" {
            return false;
        }
        let prev_is_prep = j > 0
            && matches!(
                clean_lower[j - 1].as_str(),
                "in" | "on" | "before" | "after" | "since" | "during" | "by" | "until" | "of"
            );
        let next_is_date_num = j + 1 < clean_lower.len()
            && clean_lower[j + 1]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit());
        prev_is_prep || next_is_date_num
    };
    let is_question = sentence_is_question
        || clause.trim_end().ends_with('?')
        || clean_lower
            .first()
            .is_some_and(|w| matches!(w.as_str(), "would" | "could" | "should" | "can" | "did"));
    let has_conditional_or_modal = is_question
        || clean_lower.iter().enumerate().any(|(j, w)| {
            if w == "may" && is_month_may(j) {
                return false;
            }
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
        if !(has_agent_subject
            || has_passive_aux
            || starts_with_verb
            || is_test_result_phrase
            || is_execution_result_phrase)
        {
            return None;
        }
        OperationalTense::PastCompleted
    } else {
        return None;
    };

    let target = extract_operational_target(&raw_tokens, &clean_lower, verb_idx, action);

    Some(ParsedOperationalClaim {
        action: action.to_string(),
        tense,
        target,
        raw_span: clause.trim().to_string(),
    })
}
