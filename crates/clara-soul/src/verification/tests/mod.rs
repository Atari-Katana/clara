mod cache_tests;
mod cove_tests;
mod operational_edge_tests;
mod operational_tests;
mod unit_date_polarity_tests;

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
use crate::retrieval::RetrievedEvidence;
use crate::storage::SoulStore;

use super::{
    ClaimCheckResult, ExtractedClaim, IndependentVerificationAnswer, VerificationModelClient,
};

pub(super) struct TestQaClient {
    pub(super) claims: Vec<ExtractedClaim>,
    pub(super) qa_answers: Mutex<VecDeque<IndependentVerificationAnswer>>,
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

pub(super) struct SeqVerifyClient {
    pub(super) claims_seq: Mutex<VecDeque<Result<Vec<ExtractedClaim>, String>>>,
    pub(super) qa_seq: Mutex<VecDeque<Result<IndependentVerificationAnswer, String>>>,
    pub(super) revise_seq: Mutex<VecDeque<Result<String, String>>>,
}

impl VerificationModelClient for SeqVerifyClient {
    fn extract_claims(&self, _: &str) -> Result<Vec<ExtractedClaim>, String> {
        self.claims_seq
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok(Vec::new()))
    }

    fn verify_question_independently(
        &self,
        _: &str,
        _: &[RetrievedEvidence],
    ) -> Result<IndependentVerificationAnswer, String> {
        self.qa_seq
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| {
                Ok(IndependentVerificationAnswer {
                    supported: true,
                    contradicted: false,
                    rationale: "Confirmed".into(),
                })
            })
    }

    fn revise_answer(&self, _: &str, _: &[ClaimCheckResult]) -> Result<String, String> {
        self.revise_seq
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok("Honest uncertainty.".into()))
    }
}

pub(super) fn seed_fact(store: &mut SoulStore, id: &str, source_id: &str, text: &str) {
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
