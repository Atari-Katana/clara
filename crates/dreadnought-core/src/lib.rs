//! `dreadnought-core`: SGLang-inspired pure-Rust serving core for Dreadnought.

pub const ENGINE_NAME: &str = "Dreadnought";

pub mod engine;
pub mod kv_cache;
pub mod radix_cache;
pub mod sampler;
pub mod scheduler;

#[cfg(test)]
mod tests {
    use super::engine::{ServingEngine, ServingModelBackend};
    use super::kv_cache::{
        KvError, PageConfig, PageId, PagedKvPool, PagedLayerAccess, SequenceKvState,
    };
    use super::radix_cache::RadixCache;
    use super::sampler::SamplingConfig;
    use super::scheduler::{RequestStatus, Scheduler, SchedulerConfig};

    #[test]
    fn radix_cache_split_lock_and_lru_eviction() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 16,
        };
        let mut pool = PagedKvPool::new_dense(page_cfg);
        let mut radix = RadixCache::new(2);

        let p0 = pool.alloc_page().unwrap();
        let p1 = pool.alloc_page().unwrap();
        let p2 = pool.alloc_page().unwrap();
        let p3 = pool.alloc_page().unwrap();

        // Insert [1, 2, 3, 4] -> pages [p0, p1]
        let n1 = radix.insert(&[1, 2, 3, 4], &[p0, p1], &mut pool);
        // Drop caller's own ref so radix holds ref_count == 1
        pool.dec_ref(p0).unwrap();
        pool.dec_ref(p1).unwrap();
        assert_eq!(radix.cached_pages(), 2);

        // Insert [1, 2, 5, 6] -> should share [p0] and split edge at block 1
        let n2 = radix.insert(&[1, 2, 5, 6], &[p0, p2], &mut pool);
        pool.dec_ref(p2).unwrap();
        assert_eq!(radix.cached_pages(), 3);
        assert_ne!(n1, n2);

        // Query [1, 2, 9, 9] -> matches 2 tokens ([p0])
        let m = radix.match_prefix(&[1, 2, 9, 9]);
        assert_eq!(m.matched_tokens, 2);
        assert_eq!(m.matched_pages, vec![p0]);

        // Lock n2 (which locks [p0, p2] path); n1 ([3, 4] leaf) remains unlocked & older
        radix.inc_lock_ref(n2);
        let freed = radix.evict(1, &mut pool);
        assert_eq!(freed, 1);
        assert_eq!(pool.ref_count(p1), 0); // p1 evicted
        assert_eq!(pool.ref_count(p2), 1); // p2 protected by lock
        assert_eq!(pool.ref_count(p0), 1); // p0 protected by lock

        // Insert [7, 8] -> p3, unlock n2 and evict
        let _ = radix.insert(&[7, 8], &[p3], &mut pool);
        pool.dec_ref(p3).unwrap();
        radix.dec_lock_ref(n2);
        let freed_more = radix.evict(10, &mut pool);
        assert_eq!(freed_more, 3);
        assert_eq!(pool.used_pages(), 0);
    }

    #[test]
    fn paged_kv_cow_and_truncate_preserve_shared_pages() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 4,
            max_pages: 8,
        };
        let mut pool = PagedKvPool::new_dense(page_cfg);
        let mut seq_a = SequenceKvState::new();
        for i in 0..3 {
            let v = (i + 1) as f32;
            seq_a
                .append_layer_token(&mut pool, 0, &[v, v], &[v * 10.0, v * 10.0])
                .unwrap();
        }
        assert_eq!(seq_a.len(), 3);
        let shared_page = seq_a.pages()[0];

        // Fork seq_b sharing the partial page
        let mut seq_b = SequenceKvState::from_matched_prefix(vec![shared_page], 3, &mut pool).unwrap();
        assert_eq!(pool.ref_count(shared_page), 2);

        // Appending to seq_b must CoW and leave seq_a untouched
        seq_b
            .append_layer_token(&mut pool, 0, &[9.0, 9.0], &[90.0, 90.0])
            .unwrap();
        assert_ne!(seq_b.pages()[0], shared_page);
        assert_eq!(pool.ref_count(shared_page), 1);

        let mut ka = Vec::new();
        let mut va = Vec::new();
        seq_a.read_layer(&pool, 0, &mut ka, &mut va);
        assert_eq!(ka, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);

        // Truncating seq_b to 2 tokens leaves seq_a at 3 tokens
        seq_b.truncate(&mut pool, 2).unwrap();
        assert_eq!(seq_b.len(), 2);
        let mut kb = Vec::new();
        let mut vb = Vec::new();
        seq_b.read_layer(&pool, 0, &mut kb, &mut vb);
        assert_eq!(kb, vec![1.0, 1.0, 2.0, 2.0]);
        assert_eq!(seq_a.len(), 3);
    }

    struct MockEchoBackend;

    impl ServingModelBackend for MockEchoBackend {
        fn forward_token_paged(
            &self,
            token_id: u32,
            pos: usize,
            kv: &mut dyn PagedLayerAccess,
        ) -> Vec<f32> {
            let k = vec![token_id as f32, pos as f32];
            let v = vec![token_id as f32 + 1.0, pos as f32 + 1.0];
            kv.append_layer_token(0, &k, &v);
            let mut all_k = Vec::new();
            let mut all_v = Vec::new();
            kv.read_layer(0, &mut all_k, &mut all_v);
            let mut logits = vec![0.0f32; 16];
            let next = ((token_id as usize + all_k.len() / 2) % 15) + 1;
            logits[next] = 10.0;
            logits
        }
    }

    #[test]
    fn continuous_batching_scheduler_and_prefix_hits() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 16,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size: 2,
            page_size: 2,
        };
        let mut engine = ServingEngine::new_dense(MockEchoBackend, page_cfg, sched_cfg, 1);

        engine.enqueue(vec![1, 2, 3, 4], 3, SamplingConfig::greedy(), None);
        let first = engine.run_to_completion();
        assert_eq!(first[0].generated_tokens.len(), 3);
        assert_eq!(engine.metrics().prefix_cache_hits, 0);

        // Second request shares the 4-token prefix [1, 2, 3, 4]
        engine.enqueue(vec![1, 2, 3, 4, 5], 3, SamplingConfig::greedy(), None);
        let second = engine.run_to_completion();
        assert_eq!(second[1].generated_tokens.len(), 3);
        assert_eq!(engine.metrics().prefix_cache_hits, 1);
    }

    #[test]
    fn finish_request_does_not_cache_partial_tail_page() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 16,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size: 2,
            page_size: 2,
        };
        let mut engine = ServingEngine::new_dense(MockEchoBackend, page_cfg.clone(), sched_cfg.clone(), 1);
        // 3-token prompt + 1 generated token => kv.len() == 3 (1 full page + 1 partial page).
        engine.enqueue(vec![1, 2, 3], 1, SamplingConfig::greedy(), None);
        let res_a = engine.run_to_completion();
        let tok0 = res_a[0].generated_tokens[0];
        assert_eq!(engine.scheduler().radix().cached_pages(), 1);
        assert_eq!(engine.scheduler().pool().used_pages(), 1);

        // Next request includes [1, 2, 3, tok0, 9] and must match a cold engine bit-identically.
        let prompt_b = vec![1, 2, 3, tok0, 9];
        engine.enqueue(prompt_b.clone(), 3, SamplingConfig::greedy(), None);
        let res_b = engine.run_to_completion();

        let mut cold = ServingEngine::new_dense(MockEchoBackend, page_cfg, sched_cfg, 1);
        cold.enqueue(prompt_b, 3, SamplingConfig::greedy(), None);
        let res_cold = cold.run_to_completion();

        assert_eq!(res_b[1].generated_tokens, res_cold[0].generated_tokens);
        assert_eq!(res_b[1].step_logits, res_cold[0].step_logits);
    }

    #[test]
    fn admit_waiting_locks_matched_prefix_before_eviction() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 3,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size: 2,
            page_size: 2,
        };
        let mut engine = ServingEngine::new_dense(MockEchoBackend, page_cfg.clone(), sched_cfg.clone(), 1);

        // Request 0 populates 3 pages ([1, 2], [3, 4], [g0, g1]) filling the entire 3-page pool.
        engine.enqueue(vec![1, 2, 3, 4], 3, SamplingConfig::greedy(), None);
        let _ = engine.run_to_completion();
        assert_eq!(engine.scheduler().radix().cached_pages(), 3);
        assert_eq!(engine.scheduler().pool().free_pages(), 0);

        // Request 1 matches [1, 2] and needs 2 additional pages (must evict [3, 4] and [g0, g1]
        // without evicting [1, 2] underneath from_matched_prefix).
        let prompt_b = vec![1, 2, 5, 6];
        engine.enqueue(prompt_b.clone(), 3, SamplingConfig::greedy(), None);
        let completed = engine.run_to_completion();

        let mut cold = ServingEngine::new_dense(MockEchoBackend, page_cfg, sched_cfg, 1);
        cold.enqueue(prompt_b, 3, SamplingConfig::greedy(), None);
        let cold_done = cold.run_to_completion();

        assert_eq!(completed[1].status, RequestStatus::Finished);
        assert_eq!(completed[1].generated_tokens, cold_done[0].generated_tokens);
        assert_eq!(engine.metrics().prefix_cache_hits, 1);
    }

    #[test]
    fn admit_waiting_defers_under_tight_max_pages_without_oom_or_lock_leak() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 4,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size: 2,
            page_size: 2,
        };
        let mut engine = ServingEngine::new_dense(MockEchoBackend, page_cfg.clone(), sched_cfg.clone(), 1);

        // Each request needs 3 pages (2 prompt + 3 decode KV tokens = 5 tokens -> 3 pages);
        // 2 concurrent requests would need 6 > 4 pages, so the second must defer cleanly.
        engine.enqueue(vec![1, 2], 4, SamplingConfig::greedy(), None);
        engine.enqueue(vec![10, 11], 4, SamplingConfig::greedy(), None);
        assert_eq!(engine.metrics().requests_completed, 0);

        let completed = engine.run_to_completion();
        assert_eq!(completed.len(), 2);
        assert_eq!(engine.metrics().requests_completed, 2);
        assert_eq!(engine.metrics().prefix_cache_lookups, 2);
        assert_eq!(engine.metrics().prefix_cache_hits, 0);
        assert_eq!(completed[0].generated_tokens.len(), 4);
        assert_eq!(completed[1].generated_tokens.len(), 4);

        // Also verify deferred admission releases speculative radix locks cleanly.
        let mut sched = Scheduler::new_dense(page_cfg, sched_cfg);
        let r0 = sched.add_request(vec![1, 2, 3, 4], 1, SamplingConfig::greedy(), None);
        assert_eq!(sched.admit_waiting(), vec![r0]);
        {
            let (pool, reqs) = sched.split_pool_and_requests();
            let kv = reqs[r0.0 as usize].kv_state.as_mut().unwrap();
            for (pos, tok) in [1u32, 2, 3, 4].into_iter().enumerate() {
                kv.append_layer_token(pool, 0, &[tok as f32, pos as f32], &[0.0, 0.0])
                    .unwrap();
            }
        }
        sched.finish_request(r0);
        assert_eq!(sched.radix().cached_pages(), 2);
        assert_eq!(sched.pool().free_pages(), 2);

        // Cache holds 2 pages ([1, 2], [3, 4]); free = 2. Running r1 reserves 2 pages, so r2
        // (matching [1, 2] and needing 2 new pages) cannot fit concurrently (2 + 2 = 4 > 3 free
        // after evicting [3, 4]) and must defer while unlocking [1, 2].
        let r1 = sched.add_request(vec![7, 8], 3, SamplingConfig::greedy(), None);
        assert_eq!(sched.admit_waiting(), vec![r1]);
        sched.add_request(vec![1, 2, 5, 6], 2, SamplingConfig::greedy(), None);
        assert!(sched.admit_waiting().is_empty());
        assert_eq!(sched.radix().cached_pages(), 1);
        // If [1, 2] lock was released on deferral, evicting it now frees the remaining page.
        assert_eq!(sched.evict_for_pages(4), 1);
        assert_eq!(sched.radix().cached_pages(), 0);
        assert_eq!(sched.pool().free_pages(), 4);
    }

    #[test]
    fn from_matched_prefix_rolls_back_refcounts_on_invalid_page() {
        let cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 4,
        };
        let mut pool = PagedKvPool::new_dense(cfg);
        let p0 = pool.alloc_page().unwrap();
        assert_eq!(pool.ref_count(p0), 1);

        let err = SequenceKvState::from_matched_prefix(vec![p0, PageId(99)], 4, &mut pool)
            .expect_err("expected InvalidPage");
        assert_eq!(err, KvError::InvalidPage(PageId(99)));
        assert_eq!(pool.ref_count(p0), 1);
    }

    #[test]
    fn deferred_admission_with_prefix_hit_records_single_lookup_and_hit() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 4,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size: 2,
            page_size: 2,
        };
        let mut engine = ServingEngine::new_dense(MockEchoBackend, page_cfg, sched_cfg, 1);

        // Request 0 populates cached block [1, 2].
        engine.enqueue(vec![1, 2, 3], 1, SamplingConfig::greedy(), None);
        let _ = engine.run_to_completion();
        assert_eq!(engine.metrics().prefix_cache_lookups, 1);
        assert_eq!(engine.metrics().prefix_cache_hits, 0);

        // Request 1 reserves 3 pages; Request 2 shares [1, 2] and needs 2 additional pages
        // (1 cached + 2 new = 3, plus Request 1's 3 > 4 max_pages), so Request 2 defers
        // across all decode steps of Request 1 before admitting once.
        engine.enqueue(vec![10, 11], 4, SamplingConfig::greedy(), None);
        engine.enqueue(vec![1, 2, 5, 6], 2, SamplingConfig::greedy(), None);
        let completed = engine.run_to_completion();
        assert_eq!(completed.len(), 3);
        assert_eq!(engine.metrics().requests_completed, 3);
        assert_eq!(engine.metrics().prefix_cache_lookups, 3);
        assert_eq!(engine.metrics().prefix_cache_hits, 1);
    }

    #[test]
    fn radix_evict_does_not_overcount_pages_with_external_refs() {
        let page_cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 4,
        };
        let mut pool = PagedKvPool::new_dense(page_cfg);
        let mut radix = RadixCache::new(2);

        let p0 = pool.alloc_page().expect("p0");
        // Keep one external ref on p0 while inserting into radix.
        radix.insert(&[1, 2], &[p0], &mut pool);
        assert_eq!(pool.ref_count(p0), 2);

        let p1 = pool.alloc_page().expect("p1");
        radix.insert(&[3, 4], &[p1], &mut pool);
        // Drop external ref on p1 so only radix owns p1.
        pool.dec_ref(p1).expect("dec p1");
        assert_eq!(pool.ref_count(p1), 1);

        let free_before = pool.free_pages();
        let freed = radix.evict(1, &mut pool);
        assert_eq!(freed, 1);
        assert_eq!(pool.free_pages(), free_before + 1);
    }
}
