use std::collections::VecDeque;
use std::sync::Mutex;

use clara_soul::config::VerificationSettings;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::retrieval::RetrievalFilter;
use clara_soul::storage::SoulStore;
use clara_soul::verification::{
    ClaimVerdict, CoVeVerifier, ExtractedClaim, IndependentVerificationAnswer,
    OperationalEvidence,
};

use crate::{seed_gpu_fact, MockVerificationClient};

#[test]
fn cove_detects_wrong_number_forged_citation_stale_operational_and_withholds_unchecked_revision() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_gpu_fact(&mut store);
    let lex = LexicalOnlyProvider::new("test", "chk1");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };
    let filter = RetrievalFilter::default();

    // 1. Supported claim passes
    let client_ok = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "BEATRICE has 16 GB VRAM".into(),
            question: "How much VRAM does BEATRICE have?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec!["16 GB".into()],
            dates: vec!["2026-01-15".into()],
            negated: false,
            quoted_span: None,
            cited_source_id: Some("beatrice_gpu".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }])])),
        qa_seq: Mutex::new(VecDeque::from([Ok(IndependentVerificationAnswer {
            supported: true,
            contradicted: false,
            rationale: "Confirmed 16 GB".into(),
        })])),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let ok_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_ok,
        &settings,
        &filter,
        "t1",
        "req1",
        "cfg1",
        "What GPU?",
        "BEATRICE has 16 GB VRAM.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(ok_res.report.overall_status, "supported_by_cited_evidence");
    assert!(!ok_res.draft_rejected);

    // 2. Wrong number ("24 GB" vs "16 GB") + revision trying to sneak in an unchecked claim -> withheld!
    let client_bad_num = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(vec![ExtractedClaim {
                claim_text: "BEATRICE has 24 GB VRAM".into(),
                question: "How much VRAM does BEATRICE have?".into(),
                entities: vec![],
                numbers_units: vec!["24 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: None,
            }]),
            // Post-revision claim check catches a newly introduced unchecked claim!
            Ok(vec![ExtractedClaim {
                claim_text: "Brand new unchecked claim about 128 GB".into(),
                question: "?".into(),
                entities: vec![],
                numbers_units: vec![],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: None,
            }]),
        ])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::from([Ok(
            "Actually BEATRICE has 128 GB.".into(),
        )])),
    };
    let bad_num_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_bad_num,
        &settings,
        &filter,
        "t2",
        "req2",
        "cfg1",
        "What GPU?",
        "BEATRICE has 24 GB VRAM.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(bad_num_res.draft_rejected);
    assert_eq!(bad_num_res.report.claims[0].verdict, ClaimVerdict::Contradicted);
    assert!(!bad_num_res.final_answer.contains("128 GB"));

    // 3. Forged citation rejected + old operational request_id rejected
    let stale_op = OperationalEvidence {
        request_id: "old_req_99".into(),
        target: "config.toml".into(),
        attempt_id: "att_1".into(),
        action: "save".into(),
        succeeded: true,
        detail: "saved earlier".into(),
        timestamp: 50,
    };
    let client_forged = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![
            ExtractedClaim {
                claim_text: "Forged source claim".into(),
                question: "Is forged source real?".into(),
                entities: vec![],
                numbers_units: vec![],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("forged_doc_xyz".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
            ExtractedClaim {
                claim_text: "I saved config.toml".into(),
                question: "Was config.toml saved in current request?".into(),
                entities: vec![],
                numbers_units: vec![],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: Some("config.toml".into()),
            },
        ])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let forged_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_forged,
        &settings,
        &filter,
        "t3",
        "req_current_3",
        "cfg1",
        "Did you save?",
        "I saved config.toml according to forged_doc_xyz.",
        true,
        false,
        &[stale_op],
    )
    .unwrap();
    assert!(forged_res.draft_rejected);
    assert_eq!(
        forged_res.report.claims[0].verdict,
        ClaimVerdict::InsufficientEvidence
    );
    assert_eq!(
        forged_res.report.claims[1].verdict,
        ClaimVerdict::InsufficientEvidence
    );
}

#[test]
fn cove_structured_unit_normalization_date_matching_negation_and_operational_tense() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_gpu_fact(&mut store);
    let lex = LexicalOnlyProvider::new("test", "chk1");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };
    let filter = RetrievalFilter::default();

    // 1. Unit equivalence: "16384 MB" == "16 GB" AND calendar date "January 15, 2026" == "2026-01-15"
    let client_equiv = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "BEATRICE has 16384 MB VRAM installed on January 15, 2026".into(),
            question: "How much VRAM was installed on January 15, 2026?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec!["16384 MB".into()],
            dates: vec!["January 15, 2026".into()],
            negated: false,
            quoted_span: None,
            cited_source_id: Some("beatrice_gpu".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }])])),
        qa_seq: Mutex::new(VecDeque::from([Ok(IndependentVerificationAnswer {
            supported: true,
            contradicted: false,
            rationale: "16384 MB equals 16 GB and January 15, 2026 matches 2026-01-15.".into(),
        })])),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let res_ok = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_equiv,
        &settings,
        &filter,
        "t_u1",
        "req_u1",
        "cfg1",
        "What GPU?",
        "BEATRICE has 16384 MB VRAM installed on January 15, 2026.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(res_ok.report.overall_status, "supported_by_cited_evidence");
    assert_eq!(res_ok.report.claims[0].verdict, ClaimVerdict::Supported);

    // 2. Date mismatch ("2026-01-16" vs "2026-01-15") -> Contradicted deterministically
    let client_bad_date = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "BEATRICE GPU was installed on 2026-01-16".into(),
            question: "When was the GPU installed?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec![],
            dates: vec!["2026-01-16".into()],
            negated: false,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: None,
        }])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let res_bad_date = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_bad_date,
        &settings,
        &filter,
        "t_d1",
        "req_d1",
        "cfg1",
        "When installed?",
        "BEATRICE GPU was installed on 2026-01-16.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(res_bad_date.draft_rejected);
    assert_eq!(
        res_bad_date.report.claims[0].verdict,
        ClaimVerdict::Contradicted
    );

    // 3. Negation polarity contradiction against positive evidence
    let client_neg = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "BEATRICE does not have an RTX 5060 Ti 16 GB".into(),
            question: "Does BEATRICE have an RTX 5060 Ti?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec!["16 GB".into()],
            dates: vec![],
            negated: true,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: None,
        }])])),
        qa_seq: Mutex::new(VecDeque::from([Ok(IndependentVerificationAnswer {
            supported: true,
            contradicted: false,
            rationale: "BEATRICE has an RTX 5060 Ti 16 GB".into(),
        })])),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let res_neg = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_neg,
        &settings,
        &filter,
        "t_neg1",
        "req_neg1",
        "cfg1",
        "Does BEATRICE have RTX 5060 Ti?",
        "BEATRICE does not have an RTX 5060 Ti 16 GB.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(res_neg.draft_rejected);
    assert_eq!(res_neg.report.claims[0].verdict, ClaimVerdict::Contradicted);

    // 4. Operational tense discrimination:
    //    Future/planned ("I will save config.toml") is NOT blocked, whereas past-completed ("I saved config.toml") IS blocked without evidence.
    let basic = VerificationSettings {
        mode: "basic".into(),
        ..Default::default()
    };
    let noop_client = MockVerificationClient {
        claims_seq: Mutex::new(VecDeque::new()),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let future_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &noop_client,
        &basic,
        &filter,
        "t_op_fut",
        "req_op_fut",
        "cfg1",
        "Plan next step",
        "I will save config.toml after your approval.",
        false,
        false,
        &[],
    )
    .unwrap();
    assert!(!future_res.draft_rejected);

    let past_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &noop_client,
        &basic,
        &filter,
        "t_op_past",
        "req_op_past",
        "cfg1",
        "Status",
        "I saved config.toml just now.",
        false,
        false,
        &[],
    )
    .unwrap();
    assert!(past_res.draft_rejected);
    assert_eq!(past_res.report.overall_status, "operational_claim_blocked");
}
