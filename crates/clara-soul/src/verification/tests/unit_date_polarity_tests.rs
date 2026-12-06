use std::collections::VecDeque;
use std::sync::Mutex;

use crate::config::VerificationSettings;
use crate::embeddings::LexicalOnlyProvider;
use crate::retrieval::{RetrievalFilter, RetrievedEvidence};
use crate::storage::SoulStore;

use super::super::*;
use super::{seed_fact, TestQaClient};

#[test]
fn quantity_normalization_matches_equivalent_units_and_rejects_mismatches() {
    // Storage: 16384 MB == 16 GB == 16 GiB == 16777216 KiB
    let q_mb = parse_quantity("16384 MB").unwrap();
    let q_gb = parse_quantity("16 GB").unwrap();
    let q_gib = parse_quantity("16 GiB").unwrap();
    let q_kib = parse_quantity("16,777,216 KiB").unwrap();
    let q_tb = parse_quantity("0.015625 TB").unwrap();
    let q_b = parse_quantity("17179869184 B").unwrap();
    assert!(quantities_match(&q_mb, &q_gb));
    assert!(quantities_match(&q_gb, &q_gib));
    assert!(quantities_match(&q_gb, &q_kib));
    assert!(quantities_match(&q_gb, &q_tb));
    assert!(quantities_match(&q_gb, &q_b));

    let q_wrong_gb = parse_quantity("24 GB").unwrap();
    assert!(!quantities_match(&q_mb, &q_wrong_gb));

    // Time: 1.5 s == 1500 ms == 1500000 us == 0.025 min
    let t_s = parse_quantity("1.5 s").unwrap();
    let t_ms = parse_quantity("1500 ms").unwrap();
    let t_us = parse_quantity("1500000 µs").unwrap();
    let t_ns = parse_quantity("1500000000 ns").unwrap();
    let t_min = parse_quantity("0.025 min").unwrap();
    let t_h = parse_quantity("0.5 h").unwrap();
    let t_30m = parse_quantity("30 min").unwrap();
    assert!(quantities_match(&t_s, &t_ms));
    assert!(quantities_match(&t_s, &t_us));
    assert!(quantities_match(&t_s, &t_ns));
    assert!(quantities_match(&t_s, &t_min));
    assert!(quantities_match(&t_h, &t_30m));
    assert!(!quantities_match(&t_s, &t_30m));

    // Frequency: 2.4 GHz == 2400 MHz == 2400000 kHz
    let f_ghz = parse_quantity("2.4 GHz").unwrap();
    let f_mhz = parse_quantity("2400 MHz").unwrap();
    let f_khz = parse_quantity("2400000 kHz").unwrap();
    let f_hz = parse_quantity("2400000000 Hz").unwrap();
    assert!(quantities_match(&f_ghz, &f_mhz));
    assert!(quantities_match(&f_ghz, &f_khz));
    assert!(quantities_match(&f_ghz, &f_hz));
    assert!(!quantities_match(&f_ghz, &parse_quantity("3.6 GHz").unwrap()));

    // Percentages and dimensionless counts (must not cross-match storage/time)
    let pct_a = parse_quantity("99.5%").unwrap();
    let pct_b = parse_quantity("99.50 percent").unwrap();
    let bare = parse_quantity("99.5").unwrap();
    assert!(quantities_match(&pct_a, &pct_b));
    assert!(!quantities_match(&pct_a, &bare));
    assert!(quantities_match(
        &parse_quantity("1,024").unwrap(),
        &parse_quantity("1024.0").unwrap()
    ));

    // Text extraction avoids dates like 2026-03-15 polluting counts
    let extracted = extract_quantities_from_text(
        "GPU has 16384 MB VRAM at 2.4 GHz, latency 1500 ms, uptime 99.5%, 32 cores on 2026-03-15.",
    );
    assert!(extracted.iter().any(|q| quantities_match(q, &q_gb)));
    assert!(extracted.iter().any(|q| quantities_match(q, &f_mhz)));
    assert!(extracted.iter().any(|q| quantities_match(q, &t_s)));
    assert!(extracted.iter().any(|q| quantities_match(q, &pct_b)));
    assert!(extracted
        .iter()
        .any(|q| quantities_match(q, &parse_quantity("32").unwrap())));
    assert!(!extracted
        .iter()
        .any(|q| quantities_match(q, &parse_quantity("2026").unwrap())));
}

#[test]
fn verify_turn_accepts_unit_equivalent_quantities_end_to_end() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(
        &mut store,
        "m_unit",
        "hw_spec",
        "Workstation GPU has 16384 MB VRAM and clock 2400 MHz with 1500 ms init time.",
    );
    let lex = LexicalOnlyProvider::new("test", "chk");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };

    let client = TestQaClient {
        claims: vec![ExtractedClaim {
            claim_text: "Workstation GPU has 16 GB VRAM at 2.4 GHz and 1.5 s init time".into(),
            question: "Does the workstation GPU have 16 GB VRAM at 2.4 GHz and 1.5 s init?".into(),
            entities: vec!["Workstation".into(), "GPU".into()],
            numbers_units: vec!["16 GB".into(), "2.4 GHz".into(), "1.5 s".into()],
            dates: vec![],
            negated: false,
            quoted_span: None,
            cited_source_id: Some("hw_spec".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }],
        qa_answers: Mutex::new(VecDeque::new()),
    };

    let out = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client,
        &settings,
        &RetrievalFilter::default(),
        "t_unit",
        "r_unit",
        "cfg",
        "Specs?",
        "Workstation GPU has 16 GB VRAM at 2.4 GHz and 1.5 s init.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(out.report.overall_status, "supported_by_cited_evidence");
    assert!(!out.draft_rejected);
}

#[test]
fn canonical_date_extraction_and_comparison() {
    let iso = parse_canonical_date("2026-03-15").unwrap();
    let slash = parse_canonical_date("2026/03/15").unwrap();
    let us = parse_canonical_date("March 15, 2026").unwrap();
    let eu = parse_canonical_date("15 Mar 2026").unwrap();
    assert_eq!(iso, slash);
    assert_eq!(iso, us);
    assert_eq!(iso, eu);

    // Invalid calendar dates rejected
    assert!(parse_canonical_date("2026-02-29").is_none());
    assert!(parse_canonical_date("2024-02-29").is_some()); // leap year
    assert!(parse_canonical_date("2026-13-01").is_none());

    let ev_dates = extract_dates_from_text(
        "Deployed on March 15, 2026 (ISO 2026-03-15) and retired 01 Apr 2026.",
    );
    assert!(ev_dates.iter().any(|d| dates_match(&iso, d)));
    assert!(!ev_dates
        .iter()
        .any(|d| dates_match(&parse_canonical_date("2026-03-16").unwrap(), d)));

    // End-to-end date normalization in verify_turn
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(
        &mut store,
        "m_date",
        "release_log",
        "Release v2 shipped on March 15, 2026.",
    );
    let lex = LexicalOnlyProvider::new("test", "chk");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };

    let client_ok = TestQaClient {
        claims: vec![ExtractedClaim {
            claim_text: "Release v2 shipped on 15 Mar 2026".into(),
            question: "When did Release v2 ship?".into(),
            entities: vec!["Release".into()],
            numbers_units: vec![],
            dates: vec!["2026-03-15".into()],
            negated: false,
            quoted_span: None,
            cited_source_id: Some("release_log".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }],
        qa_answers: Mutex::new(VecDeque::new()),
    };
    let ok_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_ok,
        &settings,
        &RetrievalFilter::default(),
        "t_date_ok",
        "r_date_ok",
        "cfg",
        "Release date?",
        "Release v2 shipped on 15 Mar 2026.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert_eq!(ok_res.report.overall_status, "supported_by_cited_evidence");

    let client_bad = TestQaClient {
        claims: vec![ExtractedClaim {
            claim_text: "Release v2 shipped on 2026-03-16".into(),
            question: "When did Release v2 ship?".into(),
            entities: vec!["Release".into()],
            numbers_units: vec![],
            dates: vec!["2026-03-16".into()],
            negated: false,
            quoted_span: None,
            cited_source_id: Some("release_log".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }],
        qa_answers: Mutex::new(VecDeque::new()),
    };
    let bad_res = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_bad,
        &settings,
        &RetrievalFilter::default(),
        "t_date_bad",
        "r_date_bad",
        "cfg",
        "Release date?",
        "Release v2 shipped on 2026-03-16.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(bad_res.draft_rejected);
    assert_eq!(bad_res.report.claims[0].verdict, ClaimVerdict::Contradicted);
    assert_eq!(
        bad_res.report.claims[0].method,
        "deterministic_date_check"
    );
}

#[test]
fn negation_and_polarity_consistency_rejects_flips_and_mismatches() {
    let mut store = SoulStore::open_in_memory().unwrap();
    seed_fact(
        &mut store,
        "m_pol",
        "gpu_doc",
        "BEATRICE has an RTX 5060 Ti 16 GB VRAM installed.",
    );
    let lex = LexicalOnlyProvider::new("test", "chk");
    let settings = VerificationSettings {
        mode: "strict".into(),
        ..Default::default()
    };

    // 1. Mismatch between claim.negated and claim_text linguistic polarity -> rejected
    let client_flag_mismatch = TestQaClient {
        claims: vec![ExtractedClaim {
            claim_text: "BEATRICE does not have 16 GB VRAM".into(),
            question: "Does BEATRICE have 16 GB VRAM?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec!["16 GB".into()],
            dates: vec![],
            negated: false, // contradicts "does not"
            quoted_span: None,
            cited_source_id: Some("gpu_doc".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }],
        qa_answers: Mutex::new(VecDeque::new()),
    };
    let res_mismatch = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_flag_mismatch,
        &settings,
        &RetrievalFilter::default(),
        "t_pol_1",
        "r_pol_1",
        "cfg",
        "GPU?",
        "BEATRICE does not have 16 GB VRAM.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(res_mismatch.draft_rejected);
    assert_eq!(
        res_mismatch.report.claims[0].verdict,
        ClaimVerdict::Contradicted
    );
    assert_eq!(
        res_mismatch.report.claims[0].method,
        "deterministic_polarity_consistency_check"
    );

    // 2. Properly flagged negated claim ("negated: true") flipped against affirmative evidence -> rejected
    let client_flipped_ev = TestQaClient {
        claims: vec![ExtractedClaim {
            claim_text: "BEATRICE does not have 16 GB VRAM".into(),
            question: "Does BEATRICE have 16 GB VRAM?".into(),
            entities: vec!["BEATRICE".into()],
            numbers_units: vec!["16 GB".into()],
            dates: vec![],
            negated: true,
            quoted_span: None,
            cited_source_id: Some("gpu_doc".into()),
            cited_revision: Some("1".into()),
            operational_target: None,
        }],
        qa_answers: Mutex::new(VecDeque::new()),
    };
    let res_flipped = CoVeVerifier::verify_turn(
        &store,
        &lex,
        None,
        &client_flipped_ev,
        &settings,
        &RetrievalFilter::default(),
        "t_pol_2",
        "r_pol_2",
        "cfg",
        "GPU?",
        "BEATRICE does not have 16 GB VRAM.",
        true,
        false,
        &[],
    )
    .unwrap();
    assert!(res_flipped.draft_rejected);
    assert_eq!(
        res_flipped.report.claims[0].verdict,
        ClaimVerdict::Contradicted
    );
    assert_eq!(
        res_flipped.report.claims[0].method,
        "deterministic_evidence_polarity_check"
    );

    // 3. Direct check of QA answer polarity flip (e.g., when QA answers positive question with
    // supported=true while claim is negated)
    let qa_flip_claim = ExtractedClaim {
        claim_text: "The service is not enabled".into(),
        question: "Is the service enabled?".into(),
        entities: vec![],
        numbers_units: vec![],
        dates: vec![],
        negated: true,
        quoted_span: None,
        cited_source_id: None,
        cited_revision: None,
        operational_target: None,
    };
    let qa_ans = IndependentVerificationAnswer {
        supported: true,
        contradicted: false,
        rationale: "Yes, the service is enabled.".into(),
    };
    assert!(check_qa_answer_polarity(&qa_flip_claim, &qa_ans).is_err());

    // 4. Matching negative claim + negative evidence passes polarity checks
    let neg_claim = ExtractedClaim {
        claim_text: "BEATRICE does not support ECC memory".into(),
        question: "Does BEATRICE support ECC memory?".into(),
        entities: vec!["BEATRICE".into()],
        numbers_units: vec![],
        dates: vec![],
        negated: true,
        quoted_span: None,
        cited_source_id: None,
        cited_revision: None,
        operational_target: None,
    };
    let neg_ev = vec![RetrievedEvidence {
        record_kind: "memory".into(),
        id: "mem_ecc".into(),
        source_id: "gpu_doc".into(),
        source_revision: "1".into(),
        locator: "line:1".into(),
        scope: "personal".into(),
        verification_status: "verified".into(),
        text: "BEATRICE does not support ECC memory.".into(),
        rrf_score: 1.0,
        lexical_rank: Some(1),
        vector_rank: None,
    }];
    assert!(validate_claim_polarity_flag(&neg_claim).is_ok());
    assert!(check_evidence_polarity_consistency(&neg_claim, &neg_ev).is_ok());
}
