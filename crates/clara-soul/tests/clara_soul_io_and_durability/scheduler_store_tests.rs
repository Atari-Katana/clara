use std::fs;
use std::sync::{mpsc as std_mpsc, Arc, Mutex};

use clara_soul::adapter::{
    AdapterError, CancellationToken, InferenceBackend, InferencePriority, InferenceRequest,
    InferenceResponse, SharedInferenceScheduler,
};
use clara_soul::memory::{
    ContextMessage, LongTermMemory, MemoryError, ShortTermMemory, StoredTurn, TurnStatus,
};
use clara_soul::storage::SoulStore;

use crate::temp_dir;

#[test]
fn shared_inference_scheduler_interactive_preempts_queued_background() {
    struct BlockingBackend {
        started: std_mpsc::Sender<()>,
        release: Mutex<Option<std_mpsc::Receiver<()>>>,
        order: Mutex<Vec<String>>,
    }

    impl InferenceBackend for BlockingBackend {
        fn backend_name(&self) -> &'static str {
            "BlockingBackend"
        }
        fn context_window(&self) -> usize {
            4096
        }
        fn count_tokens(&self, text: &str) -> Option<usize> {
            Some(text.len().max(1))
        }
        fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
            if let Some(rx) = self.release.lock().unwrap().take() {
                let _ = self.started.send(());
                let _ = rx.recv();
            }
            self.order.lock().unwrap().push(req.request_id.clone());
            Ok(InferenceResponse {
                backend: "BlockingBackend".into(),
                text: req.request_id.clone(),
                reasoning_meta: None,
                token_ids: vec![1],
                prompt_tokens: 1,
                completion_tokens: 1,
                exact_token_counts: true,
                ttft_ms: 0.1,
                total_ms: 0.2,
                kv_compression_ratio: None,
                prefix_cache_hits: 0,
                draft_acceptance_rate: None,
            })
        }
    }

    let (started_tx, started_rx) = std_mpsc::channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    let backend = Arc::new(BlockingBackend {
        started: started_tx,
        release: Mutex::new(Some(release_rx)),
        order: Mutex::new(Vec::new()),
    });
    let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

    let mk = |id: &str, prio: InferencePriority| InferenceRequest {
        request_id: id.into(),
        priority: prio,
        messages: vec![ContextMessage {
            role: "user".into(),
            content: id.into(),
        }],
        max_new_tokens: 8,
        temperature: 0.0,
        cancellation: CancellationToken::new(),
    };

    let s0 = Arc::clone(&sched);
    let h0 = std::thread::spawn(move || {
        s0.submit(&mk("bg_running", InferencePriority::Background))
            .unwrap()
    });
    started_rx.recv().unwrap();

    let s1 = Arc::clone(&sched);
    let h1 = std::thread::spawn(move || {
        s1.submit(&mk("bg_queued", InferencePriority::Background))
            .unwrap()
    });
    while sched.queued_len() < 1 {
        std::thread::yield_now();
    }

    let s2 = Arc::clone(&sched);
    let h2 = std::thread::spawn(move || {
        s2.submit(&mk("ver_queued", InferencePriority::Verification))
            .unwrap()
    });
    while sched.queued_len() < 2 {
        std::thread::yield_now();
    }

    let s3 = Arc::clone(&sched);
    let h3 = std::thread::spawn(move || {
        s3.submit(&mk("int_preempt", InferencePriority::Interactive))
            .unwrap()
    });
    while sched.queued_len() < 3 {
        std::thread::yield_now();
    }

    assert!(sched.should_background_yield());
    release_tx.send(()).unwrap();
    for h in [h0, h1, h2, h3] {
        h.join().unwrap();
    }

    let order = backend.order.lock().unwrap().clone();
    assert_eq!(
        order,
        vec!["bg_running", "int_preempt", "ver_queued", "bg_queued"]
    );
}

#[test]
fn concurrent_soul_store_open_serializes_migrations_cleanly() {
    let dir = temp_dir("concurrent_open");
    let workers = 8usize;

    for round in 0..5usize {
        let db_path = Arc::new(dir.join(format!("soul_round_{round}.db")));
        let barrier = Arc::new(std::sync::Barrier::new(workers));

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let path = Arc::clone(&db_path);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let store =
                    SoulStore::open(&path).expect("concurrent SoulStore::open must succeed");
                assert_eq!(store.schema_version().unwrap(), 2);
                assert!(store.check_fts5_available().unwrap());
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrupt_turn_envelope_fails_cleanly_while_unpaged_history_avoids_decompression() {
    let mut store = SoulStore::open_in_memory().unwrap();
    for i in 1..=10i64 {
        LongTermMemory::record_turn_with_outbox(
            &mut store,
            &StoredTurn {
                turn_id: format!("tc_{i}"),
                session_id: "s_corrupt".into(),
                request_id: format!("rc_{i}"),
                seq: i,
                role: "user".into(),
                status: TurnStatus::AcceptedUser,
                persona_revision: "rev0".into(),
                created_at: 100 + i,
                content: format!("Turn content {i}"),
            },
            None,
            None,
            32,
            false,
        )
        .unwrap();
    }

    // Corrupt turn 1's envelope directly in SQLite.
    store
        .conn()
        .execute(
            "UPDATE turns SET envelope = X'DEADBEEF' WHERE turn_id = 'tc_1'",
            [],
        )
        .unwrap();

    // Paging latest 5 turns (seq 6..=10) must not decompress turn 1 and succeeds.
    let recent = ShortTermMemory::page_turns(&store, "s_corrupt", None, 5).unwrap();
    assert_eq!(recent.len(), 5);
    assert_eq!(recent[0].seq, 6);
    assert_eq!(recent[4].seq, 10);

    // Paging older turns including seq 1 surfaces MemoryError::Codec cleanly.
    let err = ShortTermMemory::page_turns(&store, "s_corrupt", Some(6), 5).unwrap_err();
    assert!(matches!(err, MemoryError::Codec(_)));
}
