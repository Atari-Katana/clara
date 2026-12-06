mod beacon_tests;
mod cove_tests;

use std::collections::VecDeque;
use std::sync::Mutex;

use clara_soul::memory::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
use clara_soul::retrieval::RetrievedEvidence;
use clara_soul::storage::SoulStore;
use clara_soul::verification::{
    ClaimCheckResult, ExtractedClaim, IndependentVerificationAnswer, VerificationModelClient,
};

pub(crate) struct MockVerificationClient {
    pub(crate) claims_seq: Mutex<VecDeque<Result<Vec<ExtractedClaim>, String>>>,
    pub(crate) qa_seq: Mutex<VecDeque<Result<IndependentVerificationAnswer, String>>>,
    pub(crate) revise_seq: Mutex<VecDeque<Result<String, String>>>,
}

impl VerificationModelClient for MockVerificationClient {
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
                    rationale: "ok".into(),
                })
            })
    }

    fn revise_answer(&self, _: &str, _: &[ClaimCheckResult]) -> Result<String, String> {
        self.revise_seq
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok("Revised safe response.".into()))
    }
}

pub(crate) fn seed_gpu_fact(store: &mut SoulStore) -> MemoryRecord {
    let rec = MemoryRecord {
        id: "mem_gpu_truth".into(),
        source_kind: SourceKind::UserAssertion,
        source_id: "beatrice_gpu".into(),
        source_revision: "1".into(),
        content_hash: MemoryRecord::compute_content_hash("BEATRICE has an RTX 5060 Ti 16 GB."),
        scope: MemoryScope::Personal,
        observed_at: 100,
        valid_from: 100,
        valid_until: None,
        verification_status: "verified".into(),
        superseded_by: None,
        confidence_hint: 0.95,
        visibility: "visible".into(),
        text_content: "BEATRICE has an RTX 5060 Ti 16 GB installed on 2026-01-15.".into(),
        unavailable_at_source: false,
    };
    LongTermMemory::upsert_item(store, &rec, 64, false).unwrap();
    rec
}
