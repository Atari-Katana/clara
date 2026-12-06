use std::collections::VecDeque;
use std::sync::Mutex;

use crate::config::VerificationSettings;
use crate::embeddings::LexicalOnlyProvider;
use crate::retrieval::RetrievalFilter;
use crate::storage::SoulStore;

use super::super::{ClaimVerdict, CoVeVerifier, ExtractedClaim, OperationalEvidence};
use super::{seed_fact, SeqVerifyClient};

#[test]
fn max_claims_truncation_rejects_draft_and_enforces_all_operational_guards() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(
        &mut store,
        "m_vrf01",
        "gpu_doc",
        "BEATRICE has 16 GB VRAM and 64 GB RAM.",
    );
    let lex = LexicalOnlyProvider::new("test", "chk");
    let settings = VerificationSettings {
        mode: "strict".into(),
        max_claims: 1,
        max_repair_attempts: 0,
        ..Default::default()
    };

    // 1. Two supported semantic claims with max_claims=1 must NOT accept draft verbatim.
    let semantic_overflow = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![
            ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM".into(),
                question: "How much VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
            ExtractedClaim {
                claim_text: "BEATRICE has 64 GB RAM".into(),
                question: "How much RAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["64 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
        ])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let res_sem = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &semantic_overflow,
        &settings,
        &RetrievalFilter::default(),
        "t_mc_1",
        "r_mc_1",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 64 GB RAM.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(res_sem.draft_rejected);
    assert!(!res_sem.report.coverage_complete);
    assert_eq!(res_sem.report.overall_status, "partial_coverage");
    assert_eq!(res_sem.report.claims[0].verdict, ClaimVerdict::Supported);
    assert_eq!(res_sem.report.claims[1].verdict, ClaimVerdict::NotChecked);
    assert_eq!(res_sem.report.claims[1].method, "max_claims_exceeded");

    // 2. Extractor tags only config.toml while answer also claims deleting prod.db.
    // Neither partial extraction nor max_claims=1 may bypass OperationalTruthGuard.
    let op_ev = vec![OperationalEvidence {
        request_id: "r_mc_2".into(),
        target: "config.toml".into(),
        attempt_id: "att_1".into(),
        action: "save".into(),
        succeeded: true,
        detail: "saved".into(),
        timestamp: 100,
    }];
    let multi_op = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![
            ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM".into(),
                question: "How much VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
            ExtractedClaim {
                claim_text: "I saved config.toml".into(),
                question: "Saved config.toml?".into(),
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
    let res_op = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &multi_op,
        &settings,
        &RetrievalFilter::default(),
        "t_mc_2",
        "r_mc_2",
        "cfg",
        "Status?",
        "BEATRICE has 16 GB VRAM. I saved config.toml, and I deleted prod.db.",
        true,
        false,
        &op_ev,
    )
    .unwrap();
    assert!(res_op.draft_rejected);
    assert!(res_op
        .report
        .claims
        .iter()
        .any(|c| c.claim_text.contains("prod.db") && c.verdict == ClaimVerdict::InsufficientEvidence));
}

#[test]
fn post_revision_rejects_empty_spoofed_augmented_and_operational_revisions() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(&mut store, "m_rev", "gpu_doc", "BEATRICE has 16 GB VRAM.");
    let lex = LexicalOnlyProvider::new("test", "chk");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };

    let make_initial_claims = || {
        vec![
            ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM".into(),
                question: "VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
            ExtractedClaim {
                claim_text: "BEATRICE has 999 cores".into(),
                question: "Cores?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["999".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: Some("gpu_doc".into()),
                cited_revision: Some("1".into()),
                operational_target: None,
            },
        ]
    };

    // (a) Empty/whitespace revision -> rejected to honest fallback
    let client_empty_rev = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(make_initial_claims()), Ok(vec![])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::from([Ok("   \n\t ".into())])),
    };
    let out_empty = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_empty_rev,
        &settings,
        &RetrievalFilter::default(),
        "t_rev_a",
        "r_rev_a",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(out_empty.draft_rejected);
    assert!(out_empty.final_answer.contains("Verified from sources"));

    // (b) Empty claim_text in post-revision extract_claims -> rejected
    let client_empty_claim = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(make_initial_claims()),
            Ok(vec![ExtractedClaim {
                claim_text: "".into(),
                question: "".into(),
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
        revise_seq: Mutex::new(VecDeque::from([Ok("Unverified filler.".into())])),
    };
    let out_empty_claim = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_empty_claim,
        &settings,
        &RetrievalFilter::default(),
        "t_rev_b",
        "r_rev_b",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(!out_empty_claim.final_answer.contains("Unverified filler"));

    // (c) Negated/augmented wrapper containing supported substring -> rejected
    let client_augmented = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(make_initial_claims()),
            Ok(vec![ExtractedClaim {
                claim_text: "It is false that BEATRICE has 16 GB VRAM and it costs 999 USD".into(),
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
            "It is false that BEATRICE has 16 GB VRAM and it costs 999 USD.".into(),
        )])),
    };
    let out_aug = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_augmented,
        &settings,
        &RetrievalFilter::default(),
        "t_rev_c",
        "r_rev_c",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(!out_aug.final_answer.contains("999 USD"));

    // (d) Revision sneaking in unverified operational claim when extract_claims omits it -> rejected
    let client_sneaky_op = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(make_initial_claims()),
            Ok(vec![ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM".into(),
                question: "VRAM?".into(),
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
            "BEATRICE has 16 GB VRAM. I saved secret.key.".into(),
        )])),
    };
    let out_sneaky_op = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_sneaky_op,
        &settings,
        &RetrievalFilter::default(),
        "t_rev_d",
        "r_rev_d",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(!out_sneaky_op.final_answer.contains("secret.key"));

    // (e) Clean revision reproducing only the supported claim -> accepted
    let client_clean = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(make_initial_claims()),
            Ok(vec![ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM.".into(),
                question: "VRAM?".into(),
                entities: vec!["BEATRICE".into()],
                numbers_units: vec!["16 GB".into()],
                dates: vec![],
                negated: false,
                quoted_span: None,
                cited_source_id: None,
                cited_revision: None,
                operational_target: None,
            }]),
        ])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::from([Ok("BEATRICE has 16 GB VRAM.".into())])),
    };
    let out_clean = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_clean,
        &settings,
        &RetrievalFilter::default(),
        "t_rev_e",
        "r_rev_e",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(out_clean.draft_rejected);
    assert_eq!(out_clean.final_answer, "BEATRICE has 16 GB VRAM.");
}
