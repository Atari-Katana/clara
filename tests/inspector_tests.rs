mod common;

use bhava::traits::{TraitKind, TraitLevel};
use clara::application::events::AppEventBus;
use clara::configuration::{MemoriaConfig, MemoriaDeploymentMode};
use clara::core::persona::Persona;
use clara::core::state::HealthStatus;
use clara::memory::memoria::MemoriaClient;
use clara::memory::orchestrator::{ExperienceInput, HistoryRange, PersonaContinuityOrchestrator};
use clara::memory::palace::EmbeddedPalaceAdapter;
use clara::persistence::{PersonaStateRepository, SqlitePersonaStateRepository};
use clara::personality::bhava::{BhavaAdapter, BhavaAuthority, EmotionalEventProposal, SqliteBhavaStore};
use common::TestMemoriaServer;
use std::sync::Arc;

#[tokio::test]
async fn persona_state_inspector_real_sources_switching_and_missing_data() {
    let server = TestMemoriaServer::start().await;
    let dir = tempfile::tempdir().unwrap();

    let repo = Arc::new(SqlitePersonaStateRepository::open(&dir.path().join("state.db")).unwrap());
    let bhava_store = Arc::new(SqliteBhavaStore::new(repo.sqlite_connection()));
    let bhava = Arc::new(BhavaAdapter::new(bhava_store));
    let palace = Arc::new(EmbeddedPalaceAdapter::new());
    let mem_cfg = MemoriaConfig {
        mode: MemoriaDeploymentMode::SelfHosted,
        base_url: server.base_url.clone(),
        api_key_env: None,
        mcp_binary: "memoria".into(),
        mcp_args: vec!["mcp".into()],
        request_timeout_secs: 5,
    };
    let memoria = Arc::new(MemoriaClient::new(mem_cfg).unwrap());
    let orchestrator = PersonaContinuityOrchestrator::new(
        bhava.clone(),
        palace,
        memoria,
        repo.clone(),
        AppEventBus::default(),
        dir.path().join("palace"),
    );

    let p1 = Persona::new("InspectorAlpha").with_trait(TraitKind::Warmth, TraitLevel::Highest);
    let p2 = Persona::new("InspectorBeta").with_trait(TraitKind::Formality, TraitLevel::Highest);
    repo.save_persona(&p1).unwrap();
    repo.save_persona(&p2).unwrap();
    bhava.initialize_persona(&p1).unwrap();
    bhava.initialize_persona(&p2).unwrap();

    // Initially p2 has no Memoria emotional transitions -> honest missing_data_notes!
    let snap_p2_empty = orchestrator
        .inspect_persona_state(p2.id, HistoryRange::Last24Hours)
        .await
        .unwrap();
    assert!(!snap_p2_empty.history.missing_data_notes.is_empty());
    assert_eq!(snap_p2_empty.bhava_health.status, HealthStatus::Healthy);
    assert_eq!(snap_p2_empty.palace_health.status, HealthStatus::Healthy);
    assert_eq!(snap_p2_empty.memoria_health.status, HealthStatus::Healthy);

    // Record real emotional event & significant experience on p1
    orchestrator
        .process_emotional_event(
            p1.id,
            "sess_insp",
            EmotionalEventProposal {
                description: "User shared heartfelt gratitude".into(),
                classification: "gratitude".into(),
                desirability: 0.8,
                praiseworthiness: 0.9,
                likelihood: 1.0,
                caused_by_user: true,
                affinity_delta: 0.1,
                trust_delta: 0.08,
                confidence: 0.9,
                source: "inspector_test".into(),
                keyword_nudges: vec![],
            },
            vec![],
        )
        .await
        .unwrap();

    let exp = orchestrator
        .record_conversation_experience(
            p1.id,
            "sess_insp",
            ExperienceInput {
                title: "Deep Reflection".into(),
                category: "milestone".into(),
                description: "Reflected on core goals together.".into(),
                emotional_relevance: 0.85,
                room: None,
                source_file: None,
                significant_for_memoria: true,
                kg_triple: None,
            },
        )
        .await
        .unwrap();

    // Inspect p1: live Bhava values + Memoria history tagged separately + Palace drilldown works
    let snap_p1 = orchestrator
        .inspect_persona_state(p1.id, HistoryRange::AllAvailable)
        .await
        .unwrap();
    assert_eq!(snap_p1.persona.id, p1.id);
    assert!(snap_p1.bhava.emotional_state.mood.joy > 0.2);
    assert_eq!(snap_p1.history.emotional_trajectory.len(), 1);
    assert_eq!(snap_p1.history.emotional_trajectory[0].source, "Memoria");
    assert_eq!(snap_p1.history.significant_experiences.len(), 1);
    assert!(!snap_p1.activity_log.is_empty());

    let detail = orchestrator
        .inspect_experience_detail(p1.id, exp.experience_id)
        .await
        .unwrap()
        .expect("experience detail must load");
    assert!(detail
        .palace_drawer
        .expect("original Palace drawer must exist")
        .content
        .contains("Reflected on core goals"));

    // Switch back to p2 -> zero stale state from p1
    let snap_p2_after = orchestrator
        .inspect_persona_state(p2.id, HistoryRange::AllAvailable)
        .await
        .unwrap();
    assert_eq!(snap_p2_after.persona.id, p2.id);
    assert!(snap_p2_after.history.significant_experiences.is_empty());
    assert!(snap_p2_after.history.emotional_trajectory.is_empty());
}
