use std::collections::VecDeque;
use std::sync::Mutex;

use clara_soul::beacons::{BeaconSourceRef, BeaconStore, RecallBeacon};
use clara_soul::config::VerificationSettings;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::memory::{LongTermMemory, MemoryRecord, MemoryScope, RetentionGovernor, SourceKind};
use clara_soul::retrieval::{RetrievalFilter, RetrievedEvidence};
use clara_soul::storage::SoulStore;
use clara_soul::verification::{
    ClaimVerdict, CoVeVerifier, ExtractedClaim, IndependentVerificationAnswer,
    OperationalEvidence, VerificationModelClient,
};

struct MockVerificationClient {
    claims_seq: Mutex<VecDeque<Result<Vec<ExtractedClaim>, String>>>,
    qa_seq: Mutex<VecDeque<Result<IndependentVerificationAnswer, String>>>,
    revise_seq: Mutex<VecDeque<Result<String, String>>>,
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

    fn revise_answer(
        &self,
        _: &str,
        _: &[clara_soul::verification::ClaimCheckResult],
    ) -> Result<String, String> {
        self.revise_seq
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| Ok("Revised safe response.".into()))
    }
}

fn seed_gpu_fact(store: &mut SoulStore) -> MemoryRecord {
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

#[test]
fn cove_detects_wrong_number_forged_citation_stale_operational_and_withholds_unchecked_revision() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_gpu_fact(&mut store);
    let lex = LexicalOnlyProvider::new("test", "chk1");
    let mut settings = VerificationSettings::default();
    settings.mode = "strict".into();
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
fn recall_beacons_return_after_distraction_cycle_guard_and_invalidation() {
    let mut store = SoulStore::open_in_memory().unwrap();
    let fact = seed_gpu_fact(&mut store);

    // Rejects invented source references
    let bad_beacon = RecallBeacon {
        id: "b_fake".into(),
        beacon_type: "hardware".into(),
        title: "Fake".into(),
        aliases: vec![],
        cue_text: "Invented".into(),
        scope: MemoryScope::Personal,
        visibility: "visible".into(),
        source_refs: vec![BeaconSourceRef {
            source_id: "nonexistent_source".into(),
            source_revision: "1".into(),
            content_hash: "00".into(),
        }],
        trigger_terms: vec!["fake".into()],
        embedding_version: None,
        pinned: false,
        disabled: false,
        priority: 1.0,
        last_activated_at: 0,
        expires_at: None,
        verification_status: "verified".into(),
    };
    assert!(BeaconStore::upsert_beacon(&mut store, &bad_beacon).is_err());

    // Add two mutually linked beacons sharing the same source_ref to test cycle guard + bounded return
    for idx in [1, 2] {
        BeaconStore::upsert_beacon(
            &mut store,
            &RecallBeacon {
                id: format!("b_gpu_{idx}"),
                beacon_type: "hardware".into(),
                title: format!("BEATRICE GPU Budget {idx}"),
                aliases: vec!["RTX 5060 Ti".into()],
                cue_text: "16 GB VRAM budget on BEATRICE".into(),
                scope: MemoryScope::Personal,
                visibility: "visible".into(),
                source_refs: vec![BeaconSourceRef {
                    source_id: fact.id.clone(),
                    source_revision: "1".into(),
                    content_hash: fact.content_hash.clone(),
                }],
                trigger_terms: vec!["model".into(), "gpu".into(), "vram".into()],
                embedding_version: None,
                pinned: false,
                disabled: false,
                priority: 1.0,
                last_activated_at: 0,
                expires_at: None,
                verification_status: "verified".into(),
            },
        )
        .unwrap();
    }

    // Unrelated distraction query suppresses hardware beacons
    let unrelated = BeaconStore::select_beacons(
        &store,
        "What is the weather in Victorian London?",
        &[MemoryScope::Personal],
        4,
        256,
        2,
    )
    .unwrap();
    assert!(unrelated.is_empty());

    // Topic return activates bounded beacons without recursive explosion
    let matched = BeaconStore::select_beacons(
        &store,
        "Should we change our GPU model?",
        &[MemoryScope::Personal],
        4,
        256,
        3,
    )
    .unwrap();
    assert!(!matched.is_empty() && matched.len() <= 2);

    // Forget invalidates backing beacons permanently
    let gov = RetentionGovernor {
        deletion_allowance: 1,
    };
    gov.forget_item(&mut store, &fact.id, "personal", "cleanup", "david")
        .unwrap();
    let after_forget = BeaconStore::select_beacons(
        &store,
        "GPU model",
        &[MemoryScope::Personal],
        4,
        256,
        1,
    )
    .unwrap();
    assert!(after_forget.is_empty());
}
