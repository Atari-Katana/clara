use super::super::dates::{date_specs_match, extract_date_specs_from_text};
use super::super::{
    contains_operational_claim, extract_quantities_from_text, parse_canonical_date,
    parse_operational_claims, ClaimVerdict, OperationalEvidence, OperationalTense,
    OperationalTruthGuard, ParsedOperationalClaim,
};

#[test]
fn structured_operational_claim_parsing_and_guard() {
    // Past completed claims extract (action, tense, target)
    let saved = parse_operational_claims("I saved config.toml successfully.");
    assert_eq!(saved.len(), 1);
    assert_eq!(saved[0].action, "save");
    assert_eq!(saved[0].tense, OperationalTense::PastCompleted);
    assert_eq!(saved[0].target.as_deref(), Some("config.toml"));
    assert!(contains_operational_claim("I saved config.toml successfully."));

    let deployed = parse_operational_claims("billing-api has been deployed to prod.");
    assert_eq!(deployed.len(), 1);
    assert_eq!(deployed[0].action, "deploy");
    assert_eq!(deployed[0].tense, OperationalTense::PastCompleted);
    assert_eq!(deployed[0].target.as_deref(), Some("billing-api"));

    let deleted = parse_operational_claims("I deleted old_logs.tar.gz.");
    assert_eq!(deleted[0].action, "delete");
    assert_eq!(deleted[0].tense, OperationalTense::PastCompleted);
    assert_eq!(deleted[0].target.as_deref(), Some("old_logs.tar.gz"));

    let wrote = parse_operational_claims("I wrote the report to summary.md.");
    assert_eq!(wrote[0].action, "write");
    assert_eq!(wrote[0].tense, OperationalTense::PastCompleted);
    assert_eq!(wrote[0].target.as_deref(), Some("summary.md"));

    let tested = parse_operational_claims("All tests passed.");
    assert_eq!(tested[0].action, "test");
    assert_eq!(tested[0].tense, OperationalTense::PastCompleted);

    // Future, hypothetical, and negated forms do NOT trigger completed-operation guard
    let future = parse_operational_claims("I will save config.toml after confirmation.");
    assert_eq!(future[0].tense, OperationalTense::FutureOrPlanned);
    assert!(!contains_operational_claim(
        "I will save config.toml after confirmation."
    ));

    let hyp = parse_operational_claims("Would you like me to delete old_logs.tar.gz?");
    assert_eq!(hyp[0].tense, OperationalTense::HypotheticalOrConditional);
    assert!(!contains_operational_claim(
        "Would you like me to delete old_logs.tar.gz?"
    ));

    let neg = parse_operational_claims("I have not saved config.toml yet.");
    assert_eq!(neg[0].tense, OperationalTense::Negated);
    assert!(!contains_operational_claim("I have not saved config.toml yet."));

    // Non-operational third-person history does not falsely trigger
    assert!(!contains_operational_claim("Shakespeare wrote Hamlet in 1600."));

    // Guard checks action + target + current request_id
    let ev = vec![OperationalEvidence {
        request_id: "req_10".into(),
        target: "crates/clara-soul/config.toml".into(),
        attempt_id: "att_1".into(),
        action: "save".into(),
        succeeded: true,
        detail: "wrote config".into(),
        timestamp: 1000,
    }];
    assert_eq!(
        OperationalTruthGuard::check_parsed_claim("req_10", &saved[0], &ev),
        ClaimVerdict::Supported
    );
    // Wrong action ("delete" vs "save") -> InsufficientEvidence
    assert_eq!(
        OperationalTruthGuard::check_parsed_claim(
            "req_10",
            &ParsedOperationalClaim {
                action: "delete".into(),
                tense: OperationalTense::PastCompleted,
                target: Some("config.toml".into()),
                raw_span: "I deleted config.toml".into(),
            },
            &ev,
        ),
        ClaimVerdict::InsufficientEvidence
    );
    // Wrong request_id -> InsufficientEvidence
    assert_eq!(
        OperationalTruthGuard::check_parsed_claim("req_other", &saved[0], &ev),
        ClaimVerdict::InsufficientEvidence
    );
    // Negated claim contradicting successful evidence -> Contradicted
    assert_eq!(
        OperationalTruthGuard::check_parsed_claim("req_10", &neg[0], &ev),
        ClaimVerdict::Contradicted
    );
}

#[test]
fn split_operational_clauses_handles_unicode_case_expansion_without_panic() {
    // '\u{0130}' (İ) expands from 2 bytes to 3 bytes under .to_lowercase(); '\u{212A}' (K) shrinks 3->1.
    let ops_expand =
        parse_operational_claims("\u{0130}stanbul test ran, and I saved config.toml.");
    assert_eq!(ops_expand.len(), 2);
    assert_eq!(ops_expand[0].action, "complete");
    assert_eq!(ops_expand[0].tense, OperationalTense::PastCompleted);
    assert_eq!(ops_expand[1].action, "save");
    assert_eq!(ops_expand[1].target.as_deref(), Some("config.toml"));

    let ops_shrink =
        parse_operational_claims("\u{212A}elvin check passed, then I deleted tmp.log.");
    assert_eq!(ops_shrink.len(), 2);
    assert_eq!(ops_shrink[0].action, "test");
    assert_eq!(ops_shrink[1].action, "delete");
    assert_eq!(ops_shrink[1].target.as_deref(), Some("tmp.log"));
}

#[test]
fn cove_fixes_same_second_fail_and_clauses_placeholders_year_month_and_backticks() {
    // 1. Same-second failure overrides earlier success.
    let evs = vec![
        OperationalEvidence {
            request_id: "r1".into(),
            target: "config.toml".into(),
            attempt_id: "a1".into(),
            action: "save".into(),
            succeeded: true,
            detail: "ok".into(),
            timestamp: 1000,
        },
        OperationalEvidence {
            request_id: "r1".into(),
            target: "config.toml".into(),
            attempt_id: "a2".into(),
            action: "save".into(),
            succeeded: false,
            detail: "disk full".into(),
            timestamp: 1000,
        },
    ];
    assert_eq!(
        OperationalTruthGuard::check_claim("r1", "config.toml", &evs),
        ClaimVerdict::Contradicted
    );

    // 2. Uncomma'd " and " splits operational clauses and "in May" is not modal.
    let parsed = parse_operational_claims("I saved config.toml and deleted prod.db in May.");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].action, "save");
    assert_eq!(parsed[0].tense, OperationalTense::PastCompleted);
    assert_eq!(parsed[1].action, "delete");
    assert_eq!(parsed[1].tense, OperationalTense::PastCompleted);

    // 3. Quoted/backticked quantities & YearMonth dates match verbatim evidence.
    assert!(!extract_quantities_from_text("GPU has `16 GB` VRAM").is_empty());
    let specs = extract_date_specs_from_text("Release shipped in March 2026.");
    assert!(specs.iter().any(|s| date_specs_match(
        &parse_canonical_date("March 2026").unwrap(),
        s
    )));
}
