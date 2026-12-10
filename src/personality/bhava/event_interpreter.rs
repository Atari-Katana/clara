use crate::core::persona::PersonaEmotionalConfig;
use bhava::mood::Emotion;
use bhava::sentiment::{analyze_sentences, SentimentResult};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProposalValidationError {
    #[error("proposal field '{0}' contains non-finite value")]
    NonFinite(&'static str),
    #[error("proposal classification cannot be empty")]
    EmptyClassification,
    #[error("proposal description cannot be empty")]
    EmptyDescription,
}

/// Unvalidated emotional interpretation proposed by conversational analysis or LLM output.
/// Must pass `EmotionalEventInterpreter::validate` and be processed by BhavaAuthority.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalEventProposal {
    pub description: String,
    pub classification: String,
    pub desirability: f32,
    pub praiseworthiness: f32,
    pub likelihood: f32,
    pub caused_by_user: bool,
    pub affinity_delta: f32,
    pub trust_delta: f32,
    pub confidence: f32,
    pub source: String,
    pub keyword_nudges: Vec<(Emotion, f32)>,
}

/// Bounds-checked and sensitivity-scaled emotional proposal ready for Bhava appraisal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidatedEmotionalProposal {
    pub description: String,
    pub classification: String,
    pub desirability: f32,
    pub praiseworthiness: f32,
    pub likelihood: f32,
    pub caused_by_user: bool,
    pub affinity_delta: f32,
    pub trust_delta: f32,
    pub significance: f32,
    pub confidence: f32,
    pub source: String,
    pub keyword_nudges: Vec<(Emotion, f32)>,
}

pub struct EmotionalEventInterpreter;

impl EmotionalEventInterpreter {
    /// Uses `bhava::sentiment::analyze_sentences` plus persona trigger keywords to interpret
    /// a conversational turn into an `EmotionalEventProposal`.
    pub fn interpret_message(
        text: &str,
        config: &PersonaEmotionalConfig,
        source: &str,
    ) -> EmotionalEventProposal {
        let doc = analyze_sentences(text);
        let overall: &SentimentResult = &doc.aggregate;
        let polarity = overall.valence.clamp(-1.0, 1.0);
        let lower = text.to_ascii_lowercase();

        let mut keyword_nudges: Vec<(Emotion, f32)> = overall
            .emotions
            .iter()
            .map(|&(e, s)| (e, (s * 0.4).clamp(-0.5, 0.5)))
            .collect();
        for rule in &config.trigger_keywords {
            if !rule.keyword.trim().is_empty()
                && lower.contains(&rule.keyword.to_ascii_lowercase())
            {
                keyword_nudges.push((rule.emotion, rule.delta.clamp(-0.5, 0.5)));
            }
        }

        let (classification, affinity_delta, trust_delta) = if polarity > 0.25 {
            ("positive_affirmation", 0.04 * polarity, 0.02 * polarity)
        } else if polarity < -0.25 {
            ("negative_tension", 0.05 * polarity, 0.03 * polarity)
        } else if lower.contains('?') {
            ("curious_inquiry", 0.01, 0.005)
        } else {
            ("neutral_exchange", 0.005, 0.002)
        };

        let mut proposal = EmotionalEventProposal {
            description: format!("Message interpreted ({classification}): {}", truncate_clean(text, 120)),
            classification: classification.to_string(),
            desirability: polarity,
            praiseworthiness: polarity * 0.7,
            likelihood: 0.9,
            caused_by_user: true,
            affinity_delta,
            trust_delta,
            confidence: (0.45 + overall.confidence * 0.45).clamp(0.1, 0.95),
            source: source.to_string(),
            keyword_nudges,
        };

        // Ensure subtle curiosity nudge on inquisitive turns even if sentiment score is near 0.
        if lower.contains('?') && proposal.keyword_nudges.is_empty() {
            proposal.keyword_nudges.push((Emotion::Interest, 0.08));
        }

        proposal
    }

    /// Validates and clamps any proposal (including LLM-suggested interpretations)
    /// so no external proposal can inject NaNs, unbounded shocks, or bypass Bhava.
    pub fn validate(
        proposal: EmotionalEventProposal,
        config: &PersonaEmotionalConfig,
    ) -> Result<ValidatedEmotionalProposal, ProposalValidationError> {
        for (name, val) in [
            ("desirability", proposal.desirability),
            ("praiseworthiness", proposal.praiseworthiness),
            ("likelihood", proposal.likelihood),
            ("affinity_delta", proposal.affinity_delta),
            ("trust_delta", proposal.trust_delta),
            ("confidence", proposal.confidence),
        ] {
            if !val.is_finite() {
                return Err(ProposalValidationError::NonFinite(name));
            }
        }
        if proposal.classification.trim().is_empty() {
            return Err(ProposalValidationError::EmptyClassification);
        }
        if proposal.description.trim().is_empty() {
            return Err(ProposalValidationError::EmptyDescription);
        }

        let sens = config.mood_sensitivity.clamp(0.1, 3.0);
        let desirability = (proposal.desirability * sens).clamp(-1.0, 1.0);
        let praiseworthiness = (proposal.praiseworthiness * sens).clamp(-1.0, 1.0);
        let likelihood = proposal.likelihood.clamp(0.0, 1.0);
        let affinity_delta = proposal.affinity_delta.clamp(-0.25, 0.25);
        let trust_delta = proposal.trust_delta.clamp(-0.20, 0.20);
        let confidence = proposal.confidence.clamp(0.0, 1.0);
        let significance = ((desirability.abs() * 0.6 + praiseworthiness.abs() * 0.4) * likelihood)
            .clamp(0.0, 1.0);
        let keyword_nudges = proposal
            .keyword_nudges
            .into_iter()
            .filter(|(_, d)| d.is_finite())
            .map(|(e, d)| (e, (d * sens).clamp(-0.6, 0.6)))
            .collect();

        Ok(ValidatedEmotionalProposal {
            description: proposal.description.trim().to_string(),
            classification: proposal.classification.trim().to_string(),
            desirability,
            praiseworthiness,
            likelihood,
            caused_by_user: proposal.caused_by_user,
            affinity_delta,
            trust_delta,
            significance,
            confidence,
            source: proposal.source,
            keyword_nudges,
        })
    }
}

fn truncate_clean(s: &str, max_chars: usize) -> String {
    let cleaned: String = s.chars().filter(|c| !c.is_control()).take(max_chars).collect();
    if s.chars().count() > max_chars {
        format!("{cleaned}...")
    } else {
        cleaned
    }
}
