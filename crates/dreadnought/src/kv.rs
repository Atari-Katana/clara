//! Key-value cache abstractions and the baseline contiguous `DenseKvCache`.

/// Abstraction over a multi-layer Key-Value cache for causal attention.
pub trait KvCache {
    /// Number of transformer layers tracked by the cache.
    fn num_layers(&self) -> usize;
    /// Number of KV heads per layer.
    fn num_kv_heads(&self) -> usize;
    /// Dimension of each attention head.
    fn head_dim(&self) -> usize;
    /// Number of fully committed tokens in the cache.
    fn seq_len(&self) -> usize;
    /// Appends one token's K and V tensors (each of length `num_kv_heads * head_dim`) for `layer`.
    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]);
    /// Reads all currently stored K and V vectors for `layer` into `out_k` and `out_v`.
    fn read_layer(&self, layer: usize, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>);
    /// Truncates every layer to at most `new_len` tokens.
    fn truncate(&mut self, new_len: usize);
    /// Clears all cached tokens.
    fn clear(&mut self);
}

/// Default contiguous FP32 KV cache used by the baseline Dreadnought AR path.
#[derive(Debug, Clone)]
pub struct DenseKvCache {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl DenseKvCache {
    /// Creates an empty `DenseKvCache` for the given transformer geometry.
    pub fn new(num_layers: usize, num_kv_heads: usize, head_dim: usize) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            keys: vec![Vec::new(); num_layers],
            values: vec![Vec::new(); num_layers],
        }
    }

    fn stride(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

impl KvCache for DenseKvCache {
    fn num_layers(&self) -> usize {
        self.num_layers
    }

    fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.head_dim
    }

    fn seq_len(&self) -> usize {
        let stride = self.stride();
        if self.num_layers == 0 || stride == 0 {
            0
        } else {
            self.keys[0].len() / stride
        }
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        let stride = self.stride();
        assert_eq!(k.len(), stride, "key slice length mismatch");
        assert_eq!(v.len(), stride, "value slice length mismatch");
        self.keys[layer].extend_from_slice(k);
        self.values[layer].extend_from_slice(v);
    }

    fn read_layer(&self, layer: usize, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>) {
        out_k.clear();
        out_k.extend_from_slice(&self.keys[layer]);
        out_v.clear();
        out_v.extend_from_slice(&self.values[layer]);
    }

    fn truncate(&mut self, new_len: usize) {
        let target_elems = new_len * self.stride();
        for layer in 0..self.num_layers {
            if self.keys[layer].len() > target_elems {
                self.keys[layer].truncate(target_elems);
                self.values[layer].truncate(target_elems);
            }
        }
    }

    fn clear(&mut self) {
        for layer in 0..self.num_layers {
            self.keys[layer].clear();
            self.values[layer].clear();
        }
    }
}
