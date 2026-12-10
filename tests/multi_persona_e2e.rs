mod common;

use bhava::traits::{TraitKind, TraitLevel};
use clara::application::lifecycle::ApplicationRuntime;
use clara::configuration::{AppConfig, MemoriaDeploymentMode};
use clara::core::persona::Persona;
use clara::core::state::HealthStatus;
use clara::memory::memoria::MemoriaHistoryStore;
use clara::memory::orchestrator::{ExperienceInput, HistoryRange};
use clara::persistence::PersonaStateRepository;
use clara::personality::bhava::{make_mood_vector, BhavaAuthority, EmotionalEventProposal};
use common::{TestLlmServer, TestMemoriaServer};

#[tokio::test]
async fn three_persona_full_lifecycle_restart_isolation_and_outage_recovery() {
    let memoria_srv = TestMemoriaServer::start().await;
    let llm_srv = TestLlmServer::start().await;
    let dir = tempfile::tempdir().unwrap();

    let mut cfg = AppConfig::with_data_dir(dir.path().to_path_buf());
    cfg.llm.base_url = llm_srv.base_url.clone();
    cfg.llm.model = "test-local-model".into();
    cfg.llm.streaming = true;
    cfg.memoria.mode = MemoriaDeploymentMode::SelfHosted;
    cfg.memoria.base_url = memoria_srv.base_url.clone();

    let clara_id;
    let aurelius_id;
    let kael_id;

    // -------------------------------------------------------------------------
    // Phase A: Create 3 independent personas, converse, trigger emotions & experiences
    // -------------------------------------------------------------------------
    {
        let rt = ApplicationRuntime::initialize(cfg.clone()).await.unwrap();

        let mut p1 = Persona::new("Clara")
            .with_trait(TraitKind::Warmth, TraitLevel::Highest)
            .with_trait(TraitKind::Empathy, TraitLevel::Highest);
        p1.emotional_config.baseline = make_mood_vector(0.3, 0.0, 0.0, 0.4, 0.3, -0.1);
        p1.emotional_config.initial_mood = p1.emotional_config.baseline.clone();
        p1.voice_config.tts_voice = "af_heart".into();

        let mut p2 = Persona::new("Aurelius")
            .with_trait(TraitKind::Formality, TraitLevel::Highest)
            .with_trait(TraitKind::Warmth, TraitLevel::Low);
        p2.emotional_config.baseline = make_mood_vector(0.0, -0.1, 0.25, 0.1, 0.3, 0.0);
        p2.emotional_config.initial_mood = p2.emotional_config.baseline.clone();
        p2.voice_config.tts_voice = "bm_george".into();

        let mut p3 = Persona::new("Kael")
            .with_trait(TraitKind::Creativity, TraitLevel::Highest)
            .with_trait(TraitKind::Humor, TraitLevel::High);
        p3.emotional_config.baseline = make_mood_vector(0.2, 0.25, 0.15, 0.2, 0.45, -0.05);
        p3.emotional_config.initial_mood = p3.emotional_config.baseline.clone();
        p3.voice_config.tts_voice = "am_michael".into();

        for p in [&p1, &p2, &p3] {
            rt.repo.save_persona(p).unwrap();
            rt.bhava.initialize_persona(p).unwrap();
        }
        clara_id = p1.id;
        aurelius_id = p2.id;
        kael_id = p3.id;

        // 1. Activate Clara, conduct 2 turns, record experience + relationship milestone
        rt.orchestrator.activate_persona(clara_id).await.unwrap();
        let (tx1, mut rx1) = tokio::sync::mpsc::channel(32);
        let turn1 = rt
            .pipeline
            .execute_turn(
                Some(clara_id),
                "Clara, I am thrilled we finished the observatory dome!",
                &cfg.llm,
                Some(tx1),
            )
            .await
            .unwrap();
        assert!(rx1.recv().await.is_some());
        assert!(turn1.palace_turn_drawer_id.is_some());
        assert!(llm_srv.last_system_prompt().unwrap().contains("Clara"));

        rt.orchestrator
            .record_relationship_event(
                clara_id,
                &turn1.session_id,
                "shared_joy",
                "Celebrated observatory milestone",
                0.20,
                0.15,
                None,
            )
            .await
            .unwrap();
        rt.orchestrator
            .record_conversation_experience(
                clara_id,
                &turn1.session_id,
                ExperienceInput {
                    title: "Observatory Dome Completed".into(),
                    category: "accomplishment".into(),
                    description: "Shared celebration over telescope dome completion.".into(),
                    emotional_relevance: 0.9,
                    room: None,
                    source_file: None,
                    significant_for_memoria: true,
                    kg_triple: Some(("User".into(), "completed".into(), "Observatory Dome".into())),
                },
            )
            .await
            .unwrap();

        // 2. Switch to Aurelius, verify zero cross-contamination and distinct voice/prompt
        rt.orchestrator.activate_persona(aurelius_id).await.unwrap();
        let turn2 = rt
            .pipeline
            .execute_turn(
                Some(aurelius_id),
                "Aurelius, review our fault-tolerance budget.",
                &cfg.llm,
                None,
            )
            .await
            .unwrap();
        assert!(turn2.palace_turn_drawer_id.is_some());
        let aurelius_sys = llm_srv.last_system_prompt().unwrap();
        assert!(aurelius_sys.contains("Aurelius"));
        assert!(!aurelius_sys.contains("observatory dome"));

        // 3. Switch to Kael, trigger negative frustration event -> Bhava updates Kael only
        rt.orchestrator.activate_persona(kael_id).await.unwrap();
        rt.orchestrator
            .process_emotional_event(
                kael_id,
                "sess_kael",
                EmotionalEventProposal {
                    description: "Build broke repeatedly before demo".into(),
                    classification: "setback".into(),
                    desirability: -0.75,
                    praiseworthiness: -0.4,
                    likelihood: 1.0,
                    caused_by_user: false,
                    affinity_delta: 0.0,
                    trust_delta: 0.0,
                    confidence: 0.9,
                    source: "e2e_test".into(),
                    keyword_nudges: vec![],
                },
                vec![],
            )
            .await
            .unwrap();
        let _turn3 = rt
            .pipeline
            .execute_turn(
                Some(kael_id),
                "Kael, let's brainstorm a creative workaround.",
                &cfg.llm,
                None,
            )
            .await
            .unwrap();

        rt.graceful_shutdown().await;
    }

    // -------------------------------------------------------------------------
    // Phase B: Restart from disk & verify continuity across Bhava, Palace, Memoria
    // -------------------------------------------------------------------------
    {
        let rt2 = ApplicationRuntime::initialize(cfg.clone()).await.unwrap();
        let rec = rt2.startup_recover().await.unwrap();
        assert_eq!(rec.interrupted_conversations_recovered, 0);

        let clara_ctx = rt2.orchestrator.activate_persona(clara_id).await.unwrap();
        assert!(clara_ctx.relationship_state.affinity > 0.2);
        assert!(!clara_ctx.recent_diary_entries.is_empty());
        assert!(!clara_ctx.significant_experiences.is_empty());
        assert!(!clara_ctx.emotional_trajectory.is_empty());

        let clara_palace = rt2
            .orchestrator
            .search_palace_for_persona(clara_id, "observatory", None, 5)
            .await
            .unwrap();
        assert!(!clara_palace.is_empty());

        let aurelius_palace = rt2
            .orchestrator
            .search_palace_for_persona(aurelius_id, "observatory", None, 5)
            .await
            .unwrap();
        assert!(
            !aurelius_palace
                .iter()
                .any(|h| h.verbatim_content.contains("observatory")),
            "Aurelius must never see Clara's memories"
        );

        let kael_snap = rt2
            .orchestrator
            .inspect_persona_state(kael_id, HistoryRange::AllAvailable)
            .await
            .unwrap();
        assert!(!kael_snap.history.emotional_trajectory.is_empty());

        // ---------------------------------------------------------------------
        // Phase C: Simulate independent Memoria outage -> Bhava still works -> recover
        // ---------------------------------------------------------------------
        memoria_srv.set_offline(true);
        let turn_during_mem_outage = rt2
            .pipeline
            .execute_turn(
                Some(clara_id),
                "Thanks for being reliable even when Memoria is down!",
                &cfg.llm,
                None,
            )
            .await
            .unwrap();
        assert!(!turn_during_mem_outage.assistant_message.content.is_empty());
        assert!(
            !rt2
                .repo
                .list_all_pending_sync_ops(Some(clara_id))
                .unwrap()
                .is_empty(),
            "failed Memoria writes must be queued in durable outbox"
        );
        let insp_degraded = rt2
            .orchestrator
            .inspect_persona_state(clara_id, HistoryRange::AllAvailable)
            .await
            .unwrap();
        assert_eq!(insp_degraded.memoria_health.status, HealthStatus::Unavailable);
        assert_eq!(insp_degraded.bhava_health.status, HealthStatus::Healthy);
        assert_eq!(insp_degraded.palace_health.status, HealthStatus::Healthy);

        // Simulate independent Palace outage while Memoria is restored
        memoria_srv.set_offline(false);
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let sync_res = rt2
            .orchestrator
            .synchronize_persona_history(clara_id)
            .await
            .unwrap();
        assert!(sync_res.succeeded >= 1);
        assert_eq!(sync_res.remaining_pending, 0);

        rt2.palace.set_simulated_offline(true);
        let turn_during_palace_outage = rt2
            .pipeline
            .execute_turn(
                Some(aurelius_id),
                "Confirm Bhava still runs during Palace outage.",
                &cfg.llm,
                None,
            )
            .await
            .unwrap();
        assert!(turn_during_palace_outage.palace_turn_drawer_id.is_none());
        assert!(
            !rt2
                .repo
                .list_all_pending_sync_ops(Some(aurelius_id))
                .unwrap()
                .is_empty(),
            "Palace write must queue durably when Palace is offline"
        );

        rt2.palace.set_simulated_offline(false);
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let sync_palace = rt2
            .orchestrator
            .synchronize_persona_history(aurelius_id)
            .await
            .unwrap();
        assert!(sync_palace.succeeded >= 1);
        assert_eq!(sync_palace.remaining_pending, 0);

        // Verify Memoria stored Clara's synced records under Clara's isolated namespace
        let clara_p = rt2.repo.get_persona(clara_id).unwrap().unwrap();
        let mem_hits = rt2
            .memoria
            .retrieve_memories(&clara_p.memoria_namespace, "reliable", 5)
            .await
            .unwrap();
        assert!(!mem_hits.is_empty());

        rt2.graceful_shutdown().await;
    }
}
