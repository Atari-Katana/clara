use dreadnought_core::kv_cache::{PageCodec, PageConfig};

use super::kv_adapter::{DreadnoughtServingEngine, PagedKvAdapter};
use crate::model::TransformerModel;

struct PagedSpecTarget<'a, C: PageCodec> {
    model: &'a TransformerModel,
    seq: &'a mut dreadnought_core::kv_cache::SequenceKvState,
    pool: &'a mut dreadnought_core::kv_cache::PagedKvPool<C>,
}

impl<'a, C: PageCodec> dreadnought_spec::eagle3::SpecTargetBackend for PagedSpecTarget<'a, C> {
    fn forward_with_hidden(
        &mut self,
        token_id: u32,
        pos: usize,
        capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut view = dreadnought_core::kv_cache::PagedSequenceView {
            seq: self.seq,
            pool: self.pool,
        };
        let mut adapter = PagedKvAdapter::new(&mut view);
        let out = self
            .model
            .forward_token_with_hidden(token_id, pos, &mut adapter, capture_layers);
        (out.logits, out.captured_hidden)
    }

    fn kv_len(&self) -> usize {
        self.seq.len()
    }

    fn rollback_kv(&mut self, new_len: usize) {
        self.seq
            .truncate(self.pool, new_len)
            .expect("paged CoW KV rollback failed");
    }
}

impl<C: PageCodec> DreadnoughtServingEngine<C> {
    /// Serves a request using RadixCache prefix reuse, CoW paged KV storage, and EAGLE-3 decoding.
    pub fn serve_speculative<D: dreadnought_spec::eagle3::Eagle3DraftModel>(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        draft: &mut D,
        spec_cfg: &dreadnought_spec::eagle3::Eagle3Config,
    ) -> (
        Vec<u32>,
        Vec<Vec<f32>>,
        dreadnought_spec::eagle3::SpeculativeStats,
    ) {
        self.serve_speculative_streaming(
            prompt,
            max_new_tokens,
            eos_token_id,
            draft,
            spec_cfg,
            &mut |_, _| {},
        )
    }

    /// Serves a request using RadixCache prefix reuse, CoW paged KV storage, and EAGLE-3 decoding,
    /// invoking `on_token(token_id, step)` as each verified/committed token is accepted (including
    /// step `0` immediately after prefill for accurate TTFT measurement).
    pub fn serve_speculative_streaming<D: dreadnought_spec::eagle3::Eagle3DraftModel>(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_token_id: Option<u32>,
        draft: &mut D,
        spec_cfg: &dreadnought_spec::eagle3::Eagle3Config,
        on_token: &mut (impl FnMut(u32, usize) + ?Sized),
    ) -> (
        Vec<u32>,
        Vec<Vec<f32>>,
        dreadnought_spec::eagle3::SpeculativeStats,
    ) {
        assert!(!prompt.is_empty(), "prompt must not be empty");
        if max_new_tokens == 0 {
            return (
                Vec::new(),
                Vec::new(),
                dreadnought_spec::eagle3::SpeculativeStats::default(),
            );
        }
        let page_size = self.inner.scheduler().pool().config().page_size;

        let max_usable = ((prompt.len() - 1) / page_size) * page_size;
        let matched = self
            .inner
            .scheduler_mut()
            .radix_mut()
            .match_prefix(&prompt[..max_usable]);

        let needed_pages = ((prompt.len() - matched.matched_tokens) + max_new_tokens + spec_cfg.draft_steps)
            .div_ceil(page_size)
            .max(1);
        {
            let sched = self.inner.scheduler_mut();
            sched.radix_mut().inc_lock_ref(matched.last_node);
            if sched.pool().free_pages() < needed_pages {
                let deficit = needed_pages - sched.pool().free_pages();
                let codec_clone = sched.pool().codec().clone();
                let mut tmp_pool = std::mem::replace(
                    sched.pool_mut(),
                    dreadnought_core::kv_cache::PagedKvPool::new_with_codec(
                        PageConfig {
                            num_layers: 0,
                            num_kv_heads: 0,
                            head_dim: 0,
                            page_size,
                            max_pages: 0,
                        },
                        codec_clone,
                    ),
                );
                let _ = sched.radix_mut().evict(deficit, &mut tmp_pool);
                *sched.pool_mut() = tmp_pool;
            }
        }

        let mut seq = dreadnought_core::kv_cache::SequenceKvState::from_matched_prefix(
            matched.matched_pages,
            matched.matched_tokens,
            self.inner.scheduler_mut().pool_mut(),
        )
        .expect("matched prefix pages must be valid");

        let uncached_prompt = &prompt[matched.matched_tokens..];
        let (generated, step_logits, stats) = {
            let (model, sched) = self.inner.split_backend_and_scheduler();
            let mut target = PagedSpecTarget {
                model,
                seq: &mut seq,
                pool: sched.pool_mut(),
            };
            dreadnought_spec::eagle3::run_eagle3_loop_streaming(
                &mut target,
                draft,
                uncached_prompt,
                max_new_tokens,
                eos_token_id,
                spec_cfg,
                on_token,
            )
        };

        let mut full_tokens = prompt.to_vec();
        full_tokens.extend_from_slice(&generated);
        let committed_len = seq.len().min(full_tokens.len());
        {
            let sched = self.inner.scheduler_mut();
            sched.radix_mut().dec_lock_ref(matched.last_node);
            let pages_to_cache = seq.pages().to_vec();
            let codec_clone = sched.pool().codec().clone();
            let mut tmp_pool = std::mem::replace(
                sched.pool_mut(),
                dreadnought_core::kv_cache::PagedKvPool::new_with_codec(
                    PageConfig {
                        num_layers: 0,
                        num_kv_heads: 0,
                        head_dim: 0,
                        page_size,
                        max_pages: 0,
                    },
                    codec_clone,
                ),
            );
            let _ = sched
                .radix_mut()
                .insert(&full_tokens[..committed_len], &pages_to_cache, &mut tmp_pool);
            seq.release_all(&mut tmp_pool);
            *sched.pool_mut() = tmp_pool;
        }

        (generated, step_logits, stats)
    }
}
