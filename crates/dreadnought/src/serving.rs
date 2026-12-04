//! Feature-gated integration between `dreadnought` and `dreadnought-core`.

use dreadnought_core::engine::{ServingEngine, ServingMetrics, ServingModelBackend};
use dreadnought_core::kv_cache::{DensePageCodec, PageCodec, PageConfig, PagedLayerAccess};
use dreadnought_core::sampler::SamplingConfig;
use dreadnought_core::scheduler::{GenerationRequest, RequestId, SchedulerConfig};

use crate::kv::KvCache;
use crate::model::TransformerModel;

/// Zero-overhead adapter bridging `dreadnought_core::kv_cache::PagedLayerAccess` to `KvCache`.
pub struct PagedKvAdapter<'a> {
    inner: &'a mut dyn PagedLayerAccess,
}

impl<'a> PagedKvAdapter<'a> {
    pub fn new(inner: &'a mut dyn PagedLayerAccess) -> Self {
        Self { inner }
    }
}

impl<'a> KvCache for PagedKvAdapter<'a> {
    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads()
    }

    fn head_dim(&self) -> usize {
        self.inner.head_dim()
    }

    fn seq_len(&self) -> usize {
        self.inner.seq_len()
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        self.inner.append_layer_token(layer, k, v);
    }

    fn read_layer(&self, layer: usize, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>) {
        self.inner.read_layer(layer, out_k, out_v);
    }

    fn truncate(&mut self, new_len: usize) {
        self.inner.truncate(new_len);
    }

    fn clear(&mut self) {
        self.inner.clear();
    }
}

impl ServingModelBackend for TransformerModel {
    fn forward_token_paged(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut dyn PagedLayerAccess,
    ) -> Vec<f32> {
        let mut adapter = PagedKvAdapter::new(kv);
        self.forward_token(token_id, pos, &mut adapter)
    }

    fn forward_token_with_hidden_paged(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut dyn PagedLayerAccess,
        capture_layers: &[usize],
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut adapter = PagedKvAdapter::new(kv);
        let out = self.forward_token_with_hidden(token_id, pos, &mut adapter, capture_layers);
        (out.logits, out.captured_hidden)
    }
}

/// Dreadnought continuous-batching serving engine backed by `dreadnought-core`.
pub struct DreadnoughtServingEngine<C: PageCodec = DensePageCodec> {
    inner: ServingEngine<TransformerModel, C>,
}

impl DreadnoughtServingEngine<DensePageCodec> {
    /// Creates a dense FP32 Dreadnought continuous-batching serving engine.
    pub fn new(model: TransformerModel, page_size: usize, max_pages: usize, max_batch_size: usize, seed: u64) -> Self {
        let cfg = model.config();
        let page_cfg = PageConfig {
            num_layers: cfg.num_layers,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            page_size,
            max_pages,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size,
            page_size,
        };
        Self {
            inner: ServingEngine::new_dense(model, page_cfg, sched_cfg, seed),
        }
    }
}

impl<C: PageCodec> DreadnoughtServingEngine<C> {
    /// Creates a Dreadnought serving engine with a custom [`PageCodec`].
    pub fn new_with_codec(
        model: TransformerModel,
        page_size: usize,
        max_pages: usize,
        max_batch_size: usize,
        codec: C,
        seed: u64,
    ) -> Self {
        let cfg = model.config();
        let page_cfg = PageConfig {
            num_layers: cfg.num_layers,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            page_size,
            max_pages,
        };
        let sched_cfg = SchedulerConfig {
            max_batch_size,
            page_size,
        };
        Self {
            inner: ServingEngine::new_with_codec(model, page_cfg, sched_cfg, codec, seed),
        }
    }

    /// Enqueues a generation request.
    pub fn enqueue(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_new_tokens: usize,
        sampling: SamplingConfig,
        eos_token_id: Option<u32>,
    ) -> RequestId {
        self.inner
            .enqueue(prompt_tokens, max_new_tokens, sampling, eos_token_id)
    }

    /// Runs all queued requests to completion.
    pub fn run_to_completion(&mut self) -> Vec<GenerationRequest> {
        self.inner.run_to_completion()
    }

    /// Returns serving metrics attributed to Dreadnought.
    pub fn metrics(&self) -> ServingMetrics {
        self.inner.metrics()
    }

    /// Provides mutable access to the inner `ServingEngine` for advanced extensions.
    pub fn inner_mut(&mut self) -> &mut ServingEngine<TransformerModel, C> {
        &mut self.inner
    }

    /// Provides read-only access to the inner `ServingEngine`.
    pub fn inner(&self) -> &ServingEngine<TransformerModel, C> {
        &self.inner
    }
}

/// RotorQuant-compressed [`PageCodec`] storing quantized KV heads inside `dreadnought-core` pages.
#[cfg(feature = "dreadnought-rotorquant")]
#[derive(Debug, Clone)]
pub struct RotorQuantPageCodec {
    quantizer: dreadnought_rotorquant::RotorQuantizer,
}

#[cfg(feature = "dreadnought-rotorquant")]
impl RotorQuantPageCodec {
    /// Creates a new [`RotorQuantPageCodec`] with runtime `mode` and deterministic rotation `seed`.
    pub fn new(mode: dreadnought_rotorquant::Mode, seed: u64) -> Self {
        Self {
            quantizer: dreadnought_rotorquant::RotorQuantizer::new(mode, seed),
        }
    }

    /// Returns the active RotorQuant mode.
    pub fn mode(&self) -> dreadnought_rotorquant::Mode {
        self.quantizer.mode()
    }
}

/// Encoded KV page holding RotorQuant-compressed vectors per layer.
#[cfg(feature = "dreadnought-rotorquant")]
#[derive(Debug, Clone)]
pub struct RotorQuantPage {
    keys: Vec<Vec<dreadnought_rotorquant::QuantizedVector>>,
    values: Vec<Vec<dreadnought_rotorquant::QuantizedVector>>,
}

#[cfg(feature = "dreadnought-rotorquant")]
impl PageCodec for RotorQuantPageCodec {
    type EncodedPage = RotorQuantPage;

    fn new_empty(&self, cfg: &PageConfig) -> Self::EncodedPage {
        let cap = cfg.page_size * cfg.num_kv_heads;
        RotorQuantPage {
            keys: (0..cfg.num_layers)
                .map(|_| Vec::with_capacity(cap))
                .collect(),
            values: (0..cfg.num_layers)
                .map(|_| Vec::with_capacity(cap))
                .collect(),
        }
    }

    fn append_token(
        &self,
        page: &mut Self::EncodedPage,
        cfg: &PageConfig,
        layer: usize,
        k: &[f32],
        v: &[f32],
    ) {
        assert_eq!(k.len(), cfg.kv_stride());
        assert_eq!(v.len(), cfg.kv_stride());
        for head in 0..cfg.num_kv_heads {
            let start = head * cfg.head_dim;
            let end = start + cfg.head_dim;
            page.keys[layer].push(self.quantizer.quantize(&k[start..end]));
            page.values[layer].push(self.quantizer.quantize(&v[start..end]));
        }
    }

    fn read_layer(
        &self,
        page: &Self::EncodedPage,
        cfg: &PageConfig,
        layer: usize,
        out_k: &mut Vec<f32>,
        out_v: &mut Vec<f32>,
    ) {
        let prev_k = out_k.len();
        let prev_v = out_v.len();
        let count = page.keys[layer].len();
        let added = count * cfg.head_dim;
        out_k.resize(prev_k + added, 0.0);
        out_v.resize(prev_v + added, 0.0);
        for (i, (qk, qv)) in page.keys[layer].iter().zip(page.values[layer].iter()).enumerate() {
            let ks = prev_k + i * cfg.head_dim;
            let vs = prev_v + i * cfg.head_dim;
            self.quantizer
                .dequantize(qk, &mut out_k[ks..ks + cfg.head_dim]);
            self.quantizer
                .dequantize(qv, &mut out_v[vs..vs + cfg.head_dim]);
        }
    }

    fn truncate_tokens(&self, page: &mut Self::EncodedPage, cfg: &PageConfig, new_tokens: usize) {
        let target_heads = new_tokens * cfg.num_kv_heads;
        for layer in 0..cfg.num_layers {
            page.keys[layer].truncate(target_heads);
            page.values[layer].truncate(target_heads);
        }
    }
}

#[cfg(feature = "dreadnought-rotorquant")]
impl DreadnoughtServingEngine<RotorQuantPageCodec> {
    /// Creates a Dreadnought serving engine using RotorQuant-compressed KV pages.
    pub fn new_with_rotorquant(
        model: TransformerModel,
        page_size: usize,
        max_pages: usize,
        max_batch_size: usize,
        mode: dreadnought_rotorquant::Mode,
        rotor_seed: u64,
        sampler_seed: u64,
    ) -> Self {
        let codec = RotorQuantPageCodec::new(mode, rotor_seed);
        Self::new_with_codec(model, page_size, max_pages, max_batch_size, codec, sampler_seed)
    }

    /// Computes uncompressed FP32 bytes divided by RotorQuant payload bytes across allocated pages.
    pub fn pool_compression_ratio(&self) -> f64 {
        let pool = self.inner.scheduler().pool();
        let head_dim = pool.config().head_dim;
        let mut head_vecs = 0usize;
        let mut comp_bytes = 0usize;
        for (_pid, page) in pool.iter_allocated() {
            for layer_k in &page.keys {
                head_vecs += layer_k.len();
                comp_bytes += layer_k.iter().map(|q| q.compressed_bytes()).sum::<usize>();
            }
            for layer_v in &page.values {
                head_vecs += layer_v.len();
                comp_bytes += layer_v.iter().map(|q| q.compressed_bytes()).sum::<usize>();
            }
        }
        if head_vecs == 0 || comp_bytes == 0 {
            return 1.0;
        }
        let fp32_bytes = head_vecs * head_dim * std::mem::size_of::<f32>();
        (fp32_bytes as f64) / (comp_bytes as f64)
    }
}

#[cfg(all(feature = "dreadnought-sglang-core", feature = "dreadnought-spec"))]
struct PagedSpecTarget<'a, C: PageCodec> {
    model: &'a TransformerModel,
    seq: &'a mut dreadnought_core::kv_cache::SequenceKvState,
    pool: &'a mut dreadnought_core::kv_cache::PagedKvPool<C>,
}

#[cfg(all(feature = "dreadnought-sglang-core", feature = "dreadnought-spec"))]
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

#[cfg(feature = "dreadnought-spec")]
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
        let page_size = self.inner.scheduler().pool().config().page_size;

        let mut matched = self.inner.scheduler_mut().radix_mut().match_prefix(prompt);
        let max_usable = ((prompt.len() - 1) / page_size) * page_size;
        if matched.matched_tokens > max_usable {
            let keep_pages = max_usable / page_size;
            matched.matched_tokens = max_usable;
            matched.matched_pages.truncate(keep_pages);
        }

        let needed_pages = ((prompt.len() - matched.matched_tokens) + max_new_tokens + spec_cfg.draft_steps)
            .div_ceil(page_size)
            .max(1);
        {
            let sched = self.inner.scheduler_mut();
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
            sched.radix_mut().inc_lock_ref(matched.last_node);
        }

        let mut seq = dreadnought_core::kv_cache::SequenceKvState::from_matched_prefix(
            matched.matched_pages,
            matched.matched_tokens,
            self.inner.scheduler_mut().pool_mut(),
        )
        .expect("matched prefix pages must be valid");

        let uncached_prompt = &prompt[matched.matched_tokens..];
        let (generated, step_logits, stats) = {
            let model = self.inner.backend().clone();
            let sched = self.inner.scheduler_mut();
            let mut target = PagedSpecTarget {
                model: &model,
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
                .insert(&full_tokens, &pages_to_cache, &mut tmp_pool);
            seq.release_all(&mut tmp_pool);
            *sched.pool_mut() = tmp_pool;
        }

        (generated, step_logits, stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dreadnought_core::kv_cache::{PagedKvPool, PagedSequenceView, SequenceKvState};

    #[test]
    fn paged_kv_adapter_truncate_and_clear_do_not_panic() {
        let cfg = PageConfig {
            num_layers: 1,
            num_kv_heads: 1,
            head_dim: 2,
            page_size: 2,
            max_pages: 4,
        };
        let mut pool = PagedKvPool::new_dense(cfg);
        let mut seq = SequenceKvState::new();
        {
            let mut view = PagedSequenceView {
                seq: &mut seq,
                pool: &mut pool,
            };
            let mut adapter = PagedKvAdapter::new(&mut view);
            adapter.append(0, &[1.0, 2.0], &[3.0, 4.0]);
            adapter.append(0, &[5.0, 6.0], &[7.0, 8.0]);
            assert_eq!(adapter.seq_len(), 2);

            adapter.truncate(1);
            assert_eq!(adapter.seq_len(), 1);
            let mut k = Vec::new();
            let mut v = Vec::new();
            adapter.read_layer(0, &mut k, &mut v);
            assert_eq!(k, vec![1.0, 2.0]);
            assert_eq!(v, vec![3.0, 4.0]);

            adapter.clear();
            assert_eq!(adapter.seq_len(), 0);
        }
        assert_eq!(pool.used_pages(), 0);
    }

    #[cfg(feature = "dreadnought-spec")]
    #[test]
    fn serve_speculative_streaming_emits_exact_tokens_in_order() {
        use crate::engine::fnv1a_logits_hash;
        use crate::model::TransformerConfig;
        use dreadnought_spec::eagle3::{Eagle3Config, Eagle3DraftHead};

        let cfg = TransformerConfig::tiny_test();
        let model = TransformerModel::new_deterministic(cfg.clone(), 42);
        let mut engine_a = DreadnoughtServingEngine::new(model.clone(), 4, 32, 2, 0);
        let mut engine_b = DreadnoughtServingEngine::new(model, 4, 32, 2, 0);

        let mut draft_a = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
        let mut draft_b = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
        let spec_cfg = Eagle3Config {
            draft_steps: 3,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 7,
        };
        let prompt = [1u32, 5, 12, 3, 27, 8];

        let (toks_a, logits_a, stats_a) =
            engine_a.serve_speculative(&prompt, 8, None, &mut draft_a, &spec_cfg);

        let mut streamed = Vec::new();
        let (toks_b, logits_b, stats_b) = engine_b.serve_speculative_streaming(
            &prompt,
            8,
            None,
            &mut draft_b,
            &spec_cfg,
            &mut |tok, step| streamed.push((step, tok)),
        );

        assert_eq!(toks_a, toks_b);
        assert_eq!(fnv1a_logits_hash(&logits_a), fnv1a_logits_hash(&logits_b));
        assert_eq!(stats_a.total_accepted, stats_b.total_accepted);
        assert_eq!(streamed.len(), toks_b.len());
        for (i, &(step, tok)) in streamed.iter().enumerate() {
            assert_eq!(step, i);
            assert_eq!(tok, toks_b[i]);
        }
    }
}
