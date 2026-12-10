mod common;

use bhava::mood::{EmotionalState, MoodState};
use clara::configuration::{MemoriaConfig, MemoriaDeploymentMode};
use clara::core::state::HealthStatus;
use clara::memory::memoria::{
    HistoricalEmotionalRecord, MemoriaClient, MemoriaHistoryStore, PersonalityDevelopmentRecord,
    RelationshipEventRecord, SignificantExperienceRecord, KIND_EMOTIONAL_TRANSITION,
};
use common::TestMemoriaServer;
use uuid::Uuid;

#[tokio::test]
async fn memoria_rest_version_control_idempotency_and_isolation() {
    let server = TestMemoriaServer::start().await;
    let cfg = MemoriaConfig {
        mode: MemoriaDeploymentMode::SelfHosted,
        base_url: server.base_url.clone(),
        api_key_env: None,
        mcp_binary: "memoria".into(),
        mcp_args: vec!["mcp".into()],
        request_timeout_secs: 5,
    };
    let client = MemoriaClient::new(cfg).unwrap();

    let ns_a = format!("persona_{}", Uuid::new_v4().simple());
    let ns_b = format!("persona_{}", Uuid::new_v4().simple());

    // Health check must reflect real server
    assert_eq!(client.health_check(&ns_a).await.status, HealthStatus::Healthy);

    // 1. Idempotent emotional transition write + duplicate prevention
    let mut state = EmotionalState::new();
    state.mood.joy = 0.65;
    let emo_rec = HistoricalEmotionalRecord {
        event_id: Uuid::new_v4(),
        persona_id: Uuid::new_v4(),
        session_id: "sess_1".into(),
        timestamp: chrono::Utc::now(),
        previous_state_ref: "Calm".into(),
        resulting_state: state,
        mood_label: MoodState::Euphoric,
        intensity: 0.65,
        triggering_event: "Celebrated milestone".into(),
        classification: "accomplishment".into(),
        significance: 0.8,
        bhava_version: "2.0.0".into(),
        provenance: "bhava_authority".into(),
        confidence: 0.9,
        palace_source_refs: vec!["drawer_123".into()],
    };
    let r1 = client
        .store_emotional_transition(&ns_a, "idem-emo-1", &emo_rec)
        .await
        .unwrap();
    assert!(!r1.deduplicated);
    let r2 = client
        .store_emotional_transition(&ns_a, "idem-emo-1", &emo_rec)
        .await
        .unwrap();
    assert!(r2.deduplicated);
    assert_eq!(r1.memory_id, r2.memory_id);
    assert_eq!(server.memory_count_for(&ns_a), 1);

    // 2. Snapshot -> Branch -> Write on branch -> Diff -> Merge -> Rollback
    client
        .create_snapshot(&ns_a, "snap_v1", "Before personality branch")
        .await
        .unwrap();
    client
        .create_branch(&ns_a, "exp_warmth", Some("snap_v1"))
        .await
        .unwrap();
    client.checkout_branch(&ns_a, "exp_warmth").await.unwrap();

    let pdev = PersonalityDevelopmentRecord {
        event_id: Uuid::new_v4(),
        persona_id: emo_rec.persona_id,
        timestamp: chrono::Utc::now(),
        trait_name: "Warmth".into(),
        previous_level: "Balanced".into(),
        new_level: "High".into(),
        trigger: "Sustained trusting conversations".into(),
        baseline_profile: None,
        resulting_profile: bhava::traits::PersonalityProfile::new("Test"),
        provenance: "bhava_growth".into(),
    };
    client
        .store_personality_development(&ns_a, "idem-pdev-1", &pdev)
        .await
        .unwrap();

    let diff_b = client.diff_branch(&ns_a, "exp_warmth").await.unwrap();
    assert_eq!(diff_b.added_count, 1);
    client.merge_branch(&ns_a, "exp_warmth").await.unwrap();
    client.checkout_branch(&ns_a, "main").await.unwrap();

    // Also test relationship & significant experience writes + governance + MCP HTTP
    let rel_rec = RelationshipEventRecord {
        event_id: Uuid::new_v4(),
        persona_id: emo_rec.persona_id,
        session_id: "sess_1".into(),
        timestamp: chrono::Utc::now(),
        category: "trust_milestone".into(),
        description: "Mutual commitment established".into(),
        affinity: 0.7,
        trust: 0.85,
        interaction_count: 12,
        provenance: "bhava".into(),
    };
    client
        .store_relationship_event(&ns_a, "idem-rel-1", &rel_rec)
        .await
        .unwrap();

    let exp_rec = SignificantExperienceRecord {
        experience_id: Uuid::new_v4(),
        persona_id: emo_rec.persona_id,
        session_id: "sess_1".into(),
        timestamp: chrono::Utc::now(),
        title: "First deep reflection".into(),
        category: "reflection".into(),
        description: "Shared creative breakthrough".into(),
        emotional_relevance: 0.88,
        palace_drawer_ref: "drawer_abc".into(),
        provenance: "orchestrator".into(),
    };
    client
        .store_significant_experience(&ns_a, "idem-exp-1", &exp_rec)
        .await
        .unwrap();

    let emo_query = client
        .query_by_kind(&ns_a, KIND_EMOTIONAL_TRANSITION, 10)
        .await
        .unwrap();
    assert_eq!(emo_query.len(), 1);

    // Namespace isolation check
    let ns_b_records = client
        .query_by_kind(&ns_b, KIND_EMOTIONAL_TRANSITION, 10)
        .await
        .unwrap();
    assert!(ns_b_records.is_empty());

    // Also test JSON-RPC 2.0 MCP endpoint over HTTP (/mcp)
    let mcp_resp = client
        .call_mcp_http(&ns_a, "memory_search", serde_json::json!({ "query": "milestone" }))
        .await
        .unwrap();
    assert!(mcp_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("memory_search"));

    // Governance + Rollback to snap_v1
    let gov = client.run_governance(&ns_a).await.unwrap();
    assert_eq!(gov["status"], "checked");
    client.rollback_snapshot(&ns_a, "snap_v1").await.unwrap();
    let after_rollback = client.retrieve_memories(&ns_a, "", 20).await.unwrap();
    assert_eq!(after_rollback.len(), 1);

    // Outage simulation -> honest Unavailable health status
    server.set_offline(true);
    assert_eq!(
        client.health_check(&ns_a).await.status,
        HealthStatus::Unavailable
    );
    server.set_offline(false);
    assert_eq!(client.health_check(&ns_a).await.status, HealthStatus::Healthy);
}
