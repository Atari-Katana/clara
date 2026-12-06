use dreadnought_core::kv_cache::{PageCodec, PageConfig};

use super::kv_adapter::DreadnoughtServingEngine;
use crate::model::TransformerModel;

/// RotorQuant-compressed [`PageCodec`] storing quantized KV heads inside `dreadnought-core` pages.
#[derive(Debug, Clone)]
pub struct RotorQuantPageCodec {
    quantizer: dreadnought_rotorquant::RotorQuantizer,
}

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
#[derive(Debug, Clone)]
pub struct RotorQuantPage {
    keys: Vec<Vec<dreadnought_rotorquant::QuantizedVector>>,
    values: Vec<Vec<dreadnought_rotorquant::QuantizedVector>>,
}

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
