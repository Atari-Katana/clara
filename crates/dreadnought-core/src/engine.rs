//! Continuous-batching serving engine loop for `dreadnought-core`.

use crate::kv_cache::{DensePageCodec, PageCodec, PageConfig, PagedLayerAccess, PagedSequenceView};
use crate::sampler::{BatchSampler, SamplingConfig};
use crate::scheduler::{GenerationRequest, RequestId, RequestStatus, Scheduler, SchedulerConfig};
use crate::ENGINE_NAME;

/// Model backend contract consumed by [`ServingEngine`].
pub trait ServingModelBackend {
    /// Runs one token forward pass at `pos`, updating `kv` layer-by-layer.
    fn forward_token_paged(&self, token_id: u32, pos: usize, kv: &mut dyn PagedLayerAccess)
        -> Vec<f32>;

    /// Runs one token forward pass and captures hidden states at `capture_layers`.
    fn forward_token_with_hidden_paged(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut dyn PagedLayerAccess,
        _capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        (self.forward_token_paged(token_id, pos, kv), Vec::new())
    }
}

/// Summary metrics reported by [`ServingEngine`].
#[derive(Debug, Clone)]
pub struct ServingMetrics {
    pub engine: &'static str,
    pub requests_completed: usize,
    pub total_generated_tokens: usize,
    pub prefix_cache_hits: usize,
    pub prefix_cache_lookups: usize,
    pub pages_in_use: usize,
}

/// SGLang-inspired continuous-batching serving engine.
pub struct ServingEngine<B: ServingModelBackend, C: PageCodec = DensePageCodec> {
    backend: B,
    scheduler: Scheduler<C>,
    sampler: BatchSampler,
}

impl<B: ServingModelBackend> ServingEngine<B, DensePageCodec> {
    /// Creates a dense FP32 serving engine.
    pub fn new_dense(
        backend: B,
        page_cfg: PageConfig,
        sched_cfg: SchedulerConfig,
        seed: u64,
    ) -> Self {
        Self::new_with_codec(backend, page_cfg, sched_cfg, DensePageCodec, seed)
    }
}

impl<B: ServingModelBackend, C: PageCodec> ServingEngine<B, C> {
    /// Creates a serving engine backed by a custom [`PageCodec`].
    pub fn new_with_codec(
        backend: B,
        page_cfg: PageConfig,
        sched_cfg: SchedulerConfig,
        codec: C,
        seed: u64,
    ) -> Self {
        Self {
            backend,
            scheduler: Scheduler::new_with_codec(page_cfg, sched_cfg, codec),
            sampler: BatchSampler::new(seed),
        }
    }

    /// Returns a reference to the model backend.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Returns a reference to the scheduler.
    pub fn scheduler(&self) -> &Scheduler<C> {
        &self.scheduler
    }

    /// Returns a mutable reference to the scheduler.
    pub fn scheduler_mut(&mut self) -> &mut Scheduler<C> {
        &mut self.scheduler
    }

    /// Splits borrows to the immutable model backend and mutable scheduler without cloning `B`.
    pub fn split_backend_and_scheduler(&mut self) -> (&B, &mut Scheduler<C>) {
        (&self.backend, &mut self.scheduler)
    }

    /// Enqueues a request into the continuous-batching scheduler.
    pub fn enqueue(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        sampling: SamplingConfig,
        eos_token_id: Option<u32>,
    ) -> RequestId {
        self.scheduler
            .add_request(prompt_tokens, max_new_tokens, sampling, eos_token_id)
    }

    /// Runs the scheduler until all queued requests finish and returns completed request snapshots.
    pub fn run_to_completion(&mut self) -> Vec<GenerationRequest> {
        while self.scheduler.has_pending_work() {
            self.scheduler.admit_waiting();
            let active_ids: Vec<RequestId> = self.scheduler.running_ids().to_vec();
            if active_ids.is_empty() {
                break;
            }

            let mut to_finish = Vec::new();
            for req_id in active_ids {
                let step_new_pages = {
                    let req = self.scheduler.request(req_id);
                    let cur_len = req.kv_state.as_ref().expect("running req must have kv").len();
                    let step_tokens = if req.pending_prefill.is_empty() {
                        1
                    } else {
                        req.pending_prefill.len()
                    };
                    let page_size = self.scheduler.pool().config().page_size;
                    (cur_len + step_tokens).div_ceil(page_size) - cur_len.div_ceil(page_size)
                };
                if step_new_pages > 0 {
                    self.scheduler.evict_for_pages(step_new_pages);
                }

                let next_logits = {
                    let (pool, requests) = self.scheduler.split_pool_and_requests();
                    let req = &mut requests[req_id.0 as usize];
                    let kv = req.kv_state.as_mut().expect("running req must have kv");
                    let mut view = PagedSequenceView { seq: kv, pool };

                    if !req.pending_prefill.is_empty() {
                        let prefill = std::mem::take(&mut req.pending_prefill);
                        let mut last = Vec::new();
                        for tok in prefill {
                            last = self.backend.forward_token_paged(tok, req.next_pos, &mut view);
                            req.next_pos += 1;
                        }
                        last
                    } else {
                        let prev_tok = *req.generated_tokens.last().expect("decode token missing");
                        let logits =
                            self.backend
                                .forward_token_paged(prev_tok, req.next_pos, &mut view);
                        req.next_pos += 1;
                        logits
                    }
                };

                let req = self.scheduler.request_mut(req_id);
                if req.max_new_tokens == 0 {
                    to_finish.push(req_id);
                    continue;
                }
                let next_tok = self.sampler.sample_one(&next_logits, &req.sampling);
                req.step_logits.push(next_logits);
                req.generated_tokens.push(next_tok);

                let hit_eos = req.eos_token_id == Some(next_tok);
                let hit_max = req.generated_tokens.len() >= req.max_new_tokens;
                if hit_eos || hit_max {
                    to_finish.push(req_id);
                }
            }

            for req_id in to_finish {
                self.scheduler.finish_request(req_id);
            }
        }

        self.scheduler.requests().to_vec()
    }

    /// Returns serving metrics attributed to Dreadnought.
    pub fn metrics(&self) -> ServingMetrics {
        let requests_completed = self
            .scheduler
            .requests()
            .iter()
            .filter(|r| r.status == RequestStatus::Finished)
            .count();
        let total_generated_tokens = self
            .scheduler
            .requests()
            .iter()
            .map(|r| r.generated_tokens.len())
            .sum();
        ServingMetrics {
            engine: ENGINE_NAME,
            requests_completed,
            total_generated_tokens,
            prefix_cache_hits: self.scheduler.radix().prefix_hits(),
            prefix_cache_lookups: self.scheduler.radix().prefix_lookups(),
            pages_in_use: self.scheduler.pool().used_pages(),
        }
    }
}
