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
    use super::kv_cache::{PageConfig, PagedKvPool, PagedLayerAccess, SequenceKvState};
    use super::radix_cache::RadixCache;
    use super::sampler::SamplingConfig;
    use super::scheduler::SchedulerConfig;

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
}
