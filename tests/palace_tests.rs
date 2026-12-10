use chrono::Utc;
use clara::core::persona::Persona;
use clara::memory::palace::{EmbeddedPalaceAdapter, PalaceExperienceStore};
use clara::memory::persona::{PersonaMemoryNamespace, ROOM_CONVERSATIONS};

#[tokio::test]
async fn palace_verbatim_persistence_isolation_diaries_kg_and_restart() {
    let dir = tempfile::tempdir().unwrap();
    let palace_root = dir.path().join("palace");

    let p1 = Persona::new("PersonaOne");
    let p2 = Persona::new("PersonaTwo");
    let ns1 = PersonaMemoryNamespace::for_persona(&palace_root, p1.id, &p1.palace_namespace, &p1.memoria_namespace);
    let ns2 = PersonaMemoryNamespace::for_persona(&palace_root, p2.id, &p2.palace_namespace, &p2.memoria_namespace);

    let drawer_id_1;
    {
        let palace = EmbeddedPalaceAdapter::new();

        // 1. Insert verbatim conversation turn + diary + KG triple for Persona 1
        drawer_id_1 = palace
            .store_conversation_turn(
                &ns1,
                "sess_alpha",
                0,
                "My secret astronomy project is building an orbital interferometer.",
                "Noted! Orbital interferometry requires picometer metrology.",
                4.5,
            )
            .await
            .unwrap();

        palace
            .write_session_diary(
                &ns1,
                "sess_alpha",
                "astronomy",
                "Discussed orbital interferometer calibration.",
                Utc::now(),
            )
            .await
            .unwrap();

        palace
            .add_knowledge_triple(
                &ns1,
                "User",
                "works_on",
                "Orbital Interferometer",
                0.95,
                Some(&drawer_id_1),
            )
            .await
            .unwrap();

        // 2. Insert completely different memory for Persona 2
        palace
            .store_conversation_turn(
                &ns2,
                "sess_beta",
                0,
                "I love sourdough baking on rainy Sundays.",
                "A warm loaf of sourdough is hard to beat.",
                3.5,
            )
            .await
            .unwrap();

        // 3. Verify retrieval + verbatim provenance for Persona 1
        let hits1 = palace
            .retrieve_memories(&ns1, "interferometer", Some(ROOM_CONVERSATIONS), 5, false)
            .await
            .unwrap();
        assert!(!hits1.is_empty());
        assert!(hits1[0].verbatim_content.contains("orbital interferometer"));
        assert_eq!(hits1[0].drawer_id, drawer_id_1);

        // 4. Verify STRICT CROSS-PERSONA ISOLATION: Persona 2 MUST NOT retrieve Persona 1's memory!
        let cross_hits = palace
            .retrieve_memories(&ns2, "interferometer", None, 10, false)
            .await
            .unwrap();
        assert!(
            !cross_hits
                .iter()
                .any(|h| h.verbatim_content.contains("interferometer")),
            "Persona 2 leaked Persona 1 private memory!"
        );
        let p2_kg = palace.query_knowledge_graph(&ns2, "User").await.unwrap();
        assert!(p2_kg.is_empty());
        let p2_diaries = palace.read_diaries(&ns2, 10).await.unwrap();
        assert!(p2_diaries.is_empty());
    }

    // 5. Simulate restart by instantiating a fresh EmbeddedPalaceAdapter on the same directory
    {
        let palace_restarted = EmbeddedPalaceAdapter::new();
        let original_drawer = palace_restarted
            .get_drawer_by_id(&ns1, &drawer_id_1)
            .await
            .unwrap()
            .expect("verbatim drawer must survive restart");
        assert!(original_drawer
            .content
            .contains("orbital interferometer"));

        let diaries = palace_restarted.read_diaries(&ns1, 5).await.unwrap();
        assert_eq!(diaries.len(), 1);
        assert!(diaries[0].content.contains("calibration"));

        let triples = palace_restarted
            .query_knowledge_graph(&ns1, "User")
            .await
            .unwrap();
        assert_eq!(triples.len(), 1);
        assert_eq!(triples[0].object, "Orbital Interferometer");
    }
}
