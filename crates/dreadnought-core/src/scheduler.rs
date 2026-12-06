//! Continuous-batching scheduler coordinating RadixCache and PagedKvPool.

use std::collections::VecDeque;

use crate::kv_cache::{DensePageCodec, PageCodec, PageConfig, PagedKvPool, SequenceKvState};
use crate::radix_cache::{NodeId, RadixCache};
use crate::sampler::SamplingConfig;

/// Unique identifier for a scheduled generation request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Lifecycle status of a scheduled request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Finished,
}

/// State tracked for each request inside [`Scheduler`].
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub id: RequestId,
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingConfig,
    pub eos_token_id: Option<u32>,
    pub status: RequestStatus,
    pub generated_tokens: Vec<u32>,
    pub step_logits: Vec<Vec<f32>>,
    pub kv_state: Option<SequenceKvState>,
    pub locked_node: Option<NodeId>,
    pub pending_prefill: Vec<u32>,
    pub next_pos: usize,
}

/// Configuration parameters for [`Scheduler`].
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_batch_size: usize,
    pub page_size: usize,
}

/// Continuous-batching scheduler owning the paged KV pool and RadixAttention prefix tree.
#[derive(Debug, Clone)]
pub struct Scheduler<C: PageCodec = DensePageCodec> {
    cfg: SchedulerConfig,
    pool: PagedKvPool<C>,
    radix: RadixCache,
    waiting: VecDeque<RequestId>,
    running: Vec<RequestId>,
    requests: Vec<GenerationRequest>,
}

impl Scheduler<DensePageCodec> {
    /// Creates a scheduler backed by a dense FP32 [`PagedKvPool`].
    pub fn new_dense(page_cfg: PageConfig, sched_cfg: SchedulerConfig) -> Self {
        Self::new_with_codec(page_cfg, sched_cfg, DensePageCodec)
    }
}

impl<C: PageCodec> Scheduler<C> {
    /// Creates a scheduler backed by a custom [`PageCodec`].
    pub fn new_with_codec(page_cfg: PageConfig, sched_cfg: SchedulerConfig, codec: C) -> Self {
        assert_eq!(page_cfg.page_size, sched_cfg.page_size);
        let radix = RadixCache::new(sched_cfg.page_size);
        let pool = PagedKvPool::new_with_codec(page_cfg, codec);
        Self {
            cfg: sched_cfg,
            pool,
            radix,
            waiting: VecDeque::new(),
            running: Vec::new(),
            requests: Vec::new(),
        }
    }

    /// Enqueues a new generation request and returns its [`RequestId`].
    pub fn add_request(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        sampling: SamplingConfig,
        eos_token_id: Option<u32>,
    ) -> RequestId {
        assert!(!prompt_tokens.is_empty(), "prompt cannot be empty");
        let id = RequestId(self.requests.len() as u64);
        self.requests.push(GenerationRequest {
            id,
            prompt_tokens,
            max_new_tokens,
            sampling,
            eos_token_id,
            status: RequestStatus::Waiting,
            generated_tokens: Vec::with_capacity(max_new_tokens),
            step_logits: Vec::with_capacity(max_new_tokens),
            kv_state: None,
            locked_node: None,
            pending_prefill: Vec::new(),
            next_pos: 0,
        });
        self.waiting.push_back(id);
        id
    }

    /// Returns `true` if any requests are still waiting or running.
    pub fn has_pending_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    fn reserved_running_pages(&self) -> usize {
        let page_size = self.cfg.page_size;
        self.running
            .iter()
            .map(|&id| {
                let req = &self.requests[id.0 as usize];
                let max_kv_tokens = req.prompt_tokens.len() + req.max_new_tokens.saturating_sub(1);
                let max_pages = max_kv_tokens.div_ceil(page_size);
                let allocated = req.kv_state.as_ref().map_or(0, |kv| kv.pages().len());
                max_pages.saturating_sub(allocated)
            })
            .sum()
    }

    /// Evicts unlocked pages from `RadixCache` until at least `needed_free` pages are free
    /// (or no evictable pages remain), returning the number of pages freed.
    pub fn evict_for_pages(&mut self, needed_free: usize) -> usize {
        if self.pool.free_pages() >= needed_free {
            return 0;
        }
        let deficit = needed_free - self.pool.free_pages();
        self.radix.evict(deficit, &mut self.pool)
    }

    /// Admits waiting requests up to `max_batch_size`, matching prefixes and evicting if needed.
    pub fn admit_waiting(&mut self) -> Vec<RequestId> {
        let mut admitted = Vec::new();
        while self.running.len() < self.cfg.max_batch_size {
            let Some(&req_id) = self.waiting.front() else {
                break;
            };
            let prompt_len = self.requests[req_id.0 as usize].prompt_tokens.len();
            let max_new = self.requests[req_id.0 as usize].max_new_tokens;
            let page_size = self.cfg.page_size;

            // Always run at least the final prompt token to obtain initial logits.
            let max_usable_tokens = ((prompt_len - 1) / page_size) * page_size;
            let matched = {
                let prompt = &self.requests[req_id.0 as usize].prompt_tokens[..max_usable_tokens];
                self.radix.match_prefix_without_stats(prompt)
            };

            // Lock matched prefix BEFORE evicting so matched pages cannot be evicted underneath.
            self.radix.inc_lock_ref(matched.last_node);

            let prefill_pages = (prompt_len - matched.matched_tokens).div_ceil(page_size);
            let max_kv_tokens = prompt_len + max_new.saturating_sub(1);
            let needed_new_pages = max_kv_tokens
                .div_ceil(page_size)
                .saturating_sub(matched.matched_pages.len())
                .max(prefill_pages);
            let reserved_running = self.reserved_running_pages();
            let evict_target = reserved_running + needed_new_pages;
            self.evict_for_pages(evict_target);

            let required_free = if self.running.is_empty() {
                prefill_pages
            } else {
                evict_target
            };
            if self.pool.free_pages() < required_free {
                // Defer admission until running requests free pages; release the speculative lock.
                self.radix.dec_lock_ref(matched.last_node);
                break;
            }

            self.waiting.pop_front();
            self.radix.record_lookup(matched.matched_tokens > 0);

            let kv_state = SequenceKvState::from_matched_prefix(
                matched.matched_pages,
                matched.matched_tokens,
                &mut self.pool,
            )
            .expect("matched prefix pages valid");

            let req = &mut self.requests[req_id.0 as usize];
            req.pending_prefill = req.prompt_tokens[matched.matched_tokens..].to_vec();
            req.next_pos = matched.matched_tokens;
            req.kv_state = Some(kv_state);
            req.locked_node = Some(matched.last_node);
            req.status = RequestStatus::Running;

            self.running.push(req_id);
            admitted.push(req_id);
        }
        admitted
    }

    /// Marks `req_id` finished, inserts its committed token sequence into `RadixCache`, and releases locks.
    pub fn finish_request(&mut self, req_id: RequestId) {
        self.running.retain(|&id| id != req_id);
        let idx = req_id.0 as usize;
        let locked = self.requests[idx].locked_node.take();
        if let Some(node) = locked {
            self.radix.dec_lock_ref(node);
        }
        if let Some(mut kv) = self.requests[idx].kv_state.take() {
            let mut full_tokens = self.requests[idx].prompt_tokens.clone();
            full_tokens.extend_from_slice(&self.requests[idx].generated_tokens);
            full_tokens.truncate(kv.len());
            let _ = self
                .radix
                .insert(&full_tokens, kv.pages(), &mut self.pool);
            kv.release_all(&mut self.pool);
        }
        self.requests[idx].status = RequestStatus::Finished;
    }

    /// Returns the currently running request IDs.
    pub fn running_ids(&self) -> &[RequestId] {
        &self.running
    }

    /// Returns a reference to the request for `id`.
    pub fn request(&self, id: RequestId) -> &GenerationRequest {
        &self.requests[id.0 as usize]
    }

    /// Returns a mutable reference to the request for `id`.
    pub fn request_mut(&mut self, id: RequestId) -> &mut GenerationRequest {
        &mut self.requests[id.0 as usize]
    }

    /// Returns a reference to all requests.
    pub fn requests(&self) -> &[GenerationRequest] {
        &self.requests
    }

    /// Returns a reference to the paged KV pool.
    pub fn pool(&self) -> &PagedKvPool<C> {
        &self.pool
    }

    /// Returns a mutable reference to the paged KV pool.
    pub fn pool_mut(&mut self) -> &mut PagedKvPool<C> {
        &mut self.pool
    }

    /// Returns a reference to the RadixAttention prefix cache.
    pub fn radix(&self) -> &RadixCache {
        &self.radix
    }

    /// Returns a mutable reference to the RadixAttention prefix cache.
    pub fn radix_mut(&mut self) -> &mut RadixCache {
        &mut self.radix
    }

    /// Splits borrow across pool, requests, and sampler cleanly for execution steps.
    pub fn split_pool_and_requests(&mut self) -> (&mut PagedKvPool<C>, &mut [GenerationRequest]) {
        (&mut self.pool, &mut self.requests)
    }
}
