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

    fn truncate(&mut self, _new_len: usize) {
        panic!("truncate is managed at sequence level in PagedKvPool");
    }

    fn clear(&mut self) {
        panic!("clear is managed at sequence level in PagedKvPool");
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
