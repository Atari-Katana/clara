use std::collections::VecDeque;
use std::sync::Mutex;

use crate::config::VerificationSettings;
use crate::embeddings::LexicalOnlyProvider;
use crate::retrieval::RetrievalFilter;
use crate::storage::SoulStore;

use super::super::claim_check::check_single_claim;
use super::super::{
    contains_operational_claim, parse_operational_claims, ClaimVerdict, CoVeVerifier,
    ExtractedClaim, OperationalEvidence, OperationalTense, OperationalTruthGuard,
};
use super::{seed_fact, SeqVerifyClient};

#[test]
fn operational_guard_retry_and_parser_edge_cases() {
    // Retry evidence: failed first attempt followed by later succeeded attempt -> Supported
    let retry_ev = vec![
        OperationalEvidence {
            request_id: "req_r".into(),
            target: "config.toml".into(),
            attempt_id: "att_1".into(),
            action: "save".into(),
            succeeded: false,
            detail: "lock busy".into(),
            timestamp: 100,
        },
        OperationalEvidence {
            request_id: "req_r".into(),
            target: "config.toml".into(),
            attempt_id: "att_2".into(),
            action: "save".into(),
            succeeded: true,
            detail: "saved".into(),
            timestamp: 105,
        },
    ];
    assert_eq!(
        OperationalTruthGuard::check_claim("req_r", "config.toml", &retry_ev),
        ClaimVerdict::Supported
    );
    let saved = parse_operational_claims("I saved config.toml.");
    assert_eq!(
        OperationalTruthGuard::check_parsed_claim("req_r", &saved[0], &retry_ev),
        ClaimVerdict::Supported
    );

    // "The build passed", "CI passed", "The tests ran", "The migration ran" -> PastCompleted
    let build_pass = parse_operational_claims("The build passed.");
    assert_eq!(build_pass.len(), 1);
    assert_eq!(build_pass[0].action, "test");
    assert_eq!(build_pass[0].tense, OperationalTense::PastCompleted);

    let ci_pass = parse_operational_claims("CI passed.");
    assert_eq!(ci_pass.len(), 1);
    assert_eq!(ci_pass[0].action, "test");
    assert_eq!(ci_pass[0].tense, OperationalTense::PastCompleted);

    let tests_ran = parse_operational_claims("The tests ran.");
    assert_eq!(tests_ran.len(), 1);
    assert_eq!(tests_ran[0].action, "complete");
    assert_eq!(tests_ran[0].tense, OperationalTense::PastCompleted);

    let mig_ran = parse_operational_claims("The migration ran.");
    assert_eq!(mig_ran.len(), 1);
    assert_eq!(mig_ran[0].action, "complete");
    assert_eq!(mig_ran[0].tense, OperationalTense::PastCompleted);

    // Future operational claim tagged with operational_target is non-blocking in check_single_claim
    let store = SoulStore::open_in_memory().unwrap();
    let lex = LexicalOnlyProvider::new("test", "chk");
    let client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::new()),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let future_claim = ExtractedClaim {
        claim_text: "I will save config.toml after confirmation".into(),
        question: "Will config.toml be saved?".into(),
        entities: vec![],
        numbers_units: vec![],
        dates: vec![],
        negated: false,
        quoted_span: None,
        cited_source_id: None,
        cited_revision: None,
        operational_target: Some("config.toml".into()),
    };
    let mut calls = 0usize;
    let res = check_single_claim(
        &store,
        &lex,
        None,
        &client,
        &RetrievalFilter::default(),
        "req_fut",
        "cfg",
        &future_claim,
        &[],
        &mut calls,
    )
    .unwrap();
    assert_eq!(res.verdict, ClaimVerdict::Supported);
}

#[test]
fn operational_dedup_checks_action_tense_post_revision_negation_and_passive_questions() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(&mut store, "m_r3", "gpu_doc", "BEATRICE has 16 GB VRAM.");
    let lex = LexicalOnlyProvider::new("test", "chk");
    let strict_no_repair = VerificationSettings {
        mode: "strict".into(),
        max_repair_attempts: 0,
        ..Default::default()
    };

    // (a1) Same target with two different actions ("saved config.toml" and "deleted config.toml"):
    // extractor only emits "saved config.toml", so "deleted config.toml" must NOT be skipped.
    let save_only_ev = vec![OperationalEvidence {
        request_id: "r_same_tgt".into(),
        target: "config.toml".into(),
        attempt_id: "att_1".into(),
        action: "save".into(),
        succeeded: true,
        detail: "saved".into(),
        timestamp: 100,
    }];
    let same_target_client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "I saved config.toml".into(),
            question: "Did I save config.toml?".into(),
            entities: vec![],
            numbers_units: vec![],
            dates: vec![],
            negated: false,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: Some("config.toml".into()),
        }])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let same_tgt_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &same_target_client,
        &strict_no_repair,
        &RetrievalFilter::default(),
        "t_r3_same_tgt",
        "r_same_tgt",
        "cfg",
        "Status?",
        "I saved config.toml, and I deleted config.toml.",
        true,
        false,
        &save_only_ev,
    )
    .unwrap();
    assert!(same_tgt_res.draft_rejected);
    assert!(same_tgt_res
        .report
        .claims
        .iter()
        .any(|c| c.claim_text.contains("deleted config.toml")
            && c.verdict == ClaimVerdict::InsufficientEvidence));

    // (a2) Future claim on same target must NOT shadow PastCompleted operational claim in draft.
    let future_shadow_client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([Ok(vec![ExtractedClaim {
            claim_text: "I will save config.toml after testing".into(),
            question: "Will I save config.toml?".into(),
            entities: vec![],
            numbers_units: vec![],
            dates: vec![],
            negated: false,
            quoted_span: None,
            cited_source_id: None,
            cited_revision: None,
            operational_target: Some("config.toml".into()),
        }])])),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let shadow_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &future_shadow_client,
        &strict_no_repair,
        &RetrievalFilter::default(),
        "t_r3_shadow",
        "r_r3_shadow",
        "cfg",
        "Status?",
        "I will save config.toml after testing, and I saved config.toml.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(shadow_res.draft_rejected);
    assert!(shadow_res
        .report
        .claims
        .iter()
        .any(|c| c.claim_text == "I saved config.toml"
            && c.verdict == ClaimVerdict::InsufficientEvidence));

    // (b) Post-revision negated operational claim contradicting succeeded runtime evidence -> rejected.
    let strict_with_repair = VerificationSettings {
        mode: "strict".into(),
        max_repair_attempts: 1,
        ..Default::default()
    };
    let neg_rev_ev = vec![OperationalEvidence {
        request_id: "r_r3_neg_rev".into(),
        target: "config.toml".into(),
        attempt_id: "att_1".into(),
        action: "save".into(),
        succeeded: true,
        detail: "saved".into(),
        timestamp: 100,
    }];
    let neg_rev_client = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::from([
            Ok(vec![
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
            ]),
            Ok(vec![ExtractedClaim {
                claim_text: "BEATRICE has 16 GB VRAM".into(),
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
        revise_seq: Mutex::new(VecDeque::from([Ok(
            "BEATRICE has 16 GB VRAM. I did not save config.toml.".into(),
        )])),
    };
    let neg_rev_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &neg_rev_client,
        &strict_with_repair,
        &RetrievalFilter::default(),
        "t_r3_neg_rev",
        "r_r3_neg_rev",
        "cfg",
        "Specs?",
        "BEATRICE has 16 GB VRAM and 999 cores.",
        true,
        false,
        &neg_rev_ev,
    )
    .unwrap();
    assert!(neg_rev_res.draft_rejected);
    assert!(!neg_rev_res.final_answer.contains("I did not save config.toml"));

    // (c) Passive/auxiliary questions ending in '?' are HypotheticalOrConditional, not PastCompleted.
    for q in [
        "Was config.toml deleted?",
        "Has config.toml been saved?",
        "Were all tests passed?",
        "Is billing-api deployed?",
    ] {
        let parsed = parse_operational_claims(q);
        assert_eq!(parsed.len(), 1, "expected 1 parsed claim for '{q}'");
        assert_eq!(
            parsed[0].tense,
            OperationalTense::HypotheticalOrConditional,
            "expected HypotheticalOrConditional for '{q}'"
        );
        assert!(!contains_operational_claim(q));
    }

    let basic_settings = VerificationSettings {
        mode: "basic".into(),
        ..Default::default()
    };
    let noop = SeqVerifyClient {
        claims_seq: Mutex::new(VecDeque::new()),
        qa_seq: Mutex::new(VecDeque::new()),
        revise_seq: Mutex::new(VecDeque::new()),
    };
    let q_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &noop,
        &basic_settings,
        &RetrievalFilter::default(),
        "t_r3_q",
        "r_r3_q",
        "cfg",
        "Status?",
        "Was config.toml deleted? Has config.toml been saved?",
        false,
        false,
        &[],
    )
    .unwrap();
    assert!(!q_res.draft_rejected);
    assert_eq!(q_res.report.overall_status, "not_checked_basic_mode");
}
