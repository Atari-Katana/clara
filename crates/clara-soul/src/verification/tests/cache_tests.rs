use std::collections::VecDeque;
use std::sync::Mutex;

use crate::embeddings::LexicalOnlyProvider;
use crate::retrieval::RetrievalFilter;
use crate::storage::SoulStore;

use super::super::claim_check::check_single_claim;
use super::super::report::compute_cache_key_with_evidence;
use super::super::{
    ClaimVerdict, EvidenceRef, ExtractedClaim, IndependentVerificationAnswer,
};
use super::{seed_fact, SeqVerifyClient};

#[test]
fn verification_cache_skips_qa_errors_and_keys_include_quote_question_locator() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(&mut store, "m_cache", "gpu_doc", "BEATRICE has 16 GB VRAM.");
    let lex = LexicalOnlyProvider::new("test", "chk");
    let filter = RetrievalFilter::default();

    let base_claim = ExtractedClaim {
        claim_text: "BEATRICE has 16 GB VRAM".into(),
        question: "How much VRAM does BEATRICE have?".into(),
        entities: vec!["BEATRICE".into()],
        numbers_units: vec!["16 GB".into()],
        dates: vec![],
        negated: false,
        quoted_span: None,
        cited_source_id: Some("gpu_doc".into()),
        cited_revision: Some("1".into()),
        operational_target: None,
    };

    // Transient QA error must NOT poison verification_cache.
    let err_client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::new()),
        qa_seq: Mutex::new(VecDeque::from([Err("transient timeout".into())])),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let mut calls = 0usize;
    let first = check_single_claim(
        &store,
        &lex,
        None,
        &err_client,
        &filter,
        "req_c1",
        "cfg",
        &base_claim,
        &[],
        &mut calls,
    )
    .unwrap();
    assert_eq!(first.verdict, ClaimVerdict::InsufficientEvidence);
    assert!(first.limitations.contains("transient timeout"));

    let ok_client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::new()),
        qa_seq: Mutex::new(VecDeque::from([Ok(IndependentVerificationAnswer {
            supported: true,
            contradicted: false,
            rationale: "Confirmed".into(),
        })])),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let second = check_single_claim(
        &store,
        &lex,
        None,
        &ok_client,
        &filter,
        "req_c2",
        "cfg",
        &base_claim,
        &[],
        &mut calls,
    )
    .unwrap();
    assert!(!second.cached);
    assert_eq!(second.verdict, ClaimVerdict::Supported);

    // Claim with a fabricated quoted_span must NOT hit the cached no-quote entry.
    let mut quoted_claim = base_claim.clone();
    quoted_claim.quoted_span = Some("fabricated verbatim quote".into());
    let third = check_single_claim(
        &store,
        &lex,
        None,
        &ok_client,
        &filter,
        "req_c3",
        "cfg",
        &quoted_claim,
        &[],
        &mut calls,
    )
    .unwrap();
    assert!(!third.cached);
    assert_eq!(third.verdict, ClaimVerdict::Contradicted);
    assert_eq!(third.method, "deterministic_exact_quote");

    // compute_cache_key distinguishes question, locator, and retains >3 source tags.
    let mut alt_q = base_claim.clone();
    alt_q.question = "Different question?".into();
    let refs_a = vec![
        EvidenceRef { source_id: "d1".into(), source_revision: "1".into(), locator: "p1".into() },
        EvidenceRef { source_id: "d2".into(), source_revision: "1".into(), locator: "p1".into() },
        EvidenceRef { source_id: "d3".into(), source_revision: "1".into(), locator: "p1".into() },
        EvidenceRef { source_id: "d4".into(), source_revision: "1".into(), locator: "p1".into() },
    ];
    let mut refs_b = refs_a.clone();
    refs_b[0].locator = "p2".into();
    let key_a = compute_cache_key_with_evidence(&base_claim, &refs_a, &[], "cfg");
    let key_q = compute_cache_key_with_evidence(&alt_q, &refs_a, &[], "cfg");
    let key_loc = compute_cache_key_with_evidence(&base_claim, &refs_b, &[], "cfg");
    assert_ne!(key_a, key_q);
    assert_ne!(key_a, key_loc);
    assert!(key_a.starts_with("d1,d2,d3,d4::"));
}
