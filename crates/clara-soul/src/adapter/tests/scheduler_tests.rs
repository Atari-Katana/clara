use std::sync::{mpsc, Arc, Mutex};

use super::super::{AdapterError, CancellationToken, InferencePriority, SharedInferenceScheduler};
use super::{mk_req, BlockingOrderBackend};

#[test]
fn scheduler_priority_ordering_and_fifo_tie_breaker() {
    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let backend = Arc::new(BlockingOrderBackend {
        started_first: started_tx,
        release_first: Mutex::new(Some(release_rx)),
        order: Mutex::new(Vec::new()),
    });
    let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

    let s0 = Arc::clone(&sched);
    let h0 = std::thread::spawn(move || {
        s0.submit(&mk_req("bg_0", InferencePriority::Background, CancellationToken::new()))
            .unwrap()
    });
    started_rx.recv().unwrap();

    let enqueue = |id: &'static str, prio: InferencePriority| {
        let s = Arc::clone(&sched);
        std::thread::spawn(move || {
            s.submit(&mk_req(id, prio, CancellationToken::new())).unwrap()
        })
    };

    let h_b1 = enqueue("bg_1", InferencePriority::Background);
    while sched.queued_len() < 1 {
        std::thread::yield_now();
    }
    let h_b2 = enqueue("bg_2", InferencePriority::Background);
    while sched.queued_len() < 2 {
        std::thread::yield_now();
    }
    let h_v1 = enqueue("ver_1", InferencePriority::Verification);
    while sched.queued_len() < 3 {
        std::thread::yield_now();
    }
    let h_i1 = enqueue("int_1", InferencePriority::Interactive);
    while sched.queued_len() < 4 {
        std::thread::yield_now();
    }
    let h_v2 = enqueue("ver_2", InferencePriority::Verification);
    while sched.queued_len() < 5 {
        std::thread::yield_now();
    }
    let h_i2 = enqueue("int_2", InferencePriority::Interactive);
    while sched.queued_len() < 6 {
        std::thread::yield_now();
    }
    assert!(sched.should_background_yield());

    release_tx.send(()).unwrap();
    for h in [h0, h_b1, h_b2, h_v1, h_i1, h_v2, h_i2] {
        let _ = h.join().unwrap();
    }

    let order = backend.order.lock().unwrap().clone();
    assert_eq!(
        order,
        vec!["bg_0", "int_1", "int_2", "ver_1", "ver_2", "bg_1", "bg_2"]
    );
    assert!(!sched.should_background_yield());
    assert_eq!(sched.total_dispatched(), 7);
}

#[test]
fn scheduler_cancels_pre_dispatch_and_queued_requests_without_running() {
    let pre_cancel = CancellationToken::new();
    pre_cancel.cancel();

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let backend = Arc::new(BlockingOrderBackend {
        started_first: started_tx,
        release_first: Mutex::new(Some(release_rx)),
        order: Mutex::new(Vec::new()),
    });
    let sched = Arc::new(SharedInferenceScheduler::new(backend.clone()));

    let pre_err = sched
        .submit(&mk_req("pre_cancelled", InferencePriority::Interactive, pre_cancel))
        .unwrap_err();
    assert_eq!(pre_err, AdapterError::Cancelled);

    let s0 = Arc::clone(&sched);
    let h0 = std::thread::spawn(move || {
        s0.submit(&mk_req("active", InferencePriority::Background, CancellationToken::new()))
            .unwrap()
    });
    started_rx.recv().unwrap();

    let queued_cancel = CancellationToken::new();
    let qc_clone = queued_cancel.clone();
    let s1 = Arc::clone(&sched);
    let h1 = std::thread::spawn(move || {
        s1.submit(&mk_req("queued_cancelled", InferencePriority::Interactive, qc_clone))
    });
    while sched.queued_len() < 1 {
        std::thread::yield_now();
    }

    let s2 = Arc::clone(&sched);
    let h2 = std::thread::spawn(move || {
        s2.submit(&mk_req("queued_valid", InferencePriority::Verification, CancellationToken::new()))
    });
    while sched.queued_len() < 2 {
        std::thread::yield_now();
    }

    queued_cancel.cancel();
    let cancelled_res = h1.join().unwrap();
    assert_eq!(cancelled_res.unwrap_err(), AdapterError::Cancelled);

    release_tx.send(()).unwrap();
    h0.join().unwrap();
    h2.join().unwrap().unwrap();

    let order = backend.order.lock().unwrap().clone();
    assert_eq!(order, vec!["active", "queued_valid"]);
    assert_eq!(sched.total_dispatched(), 2);
}
