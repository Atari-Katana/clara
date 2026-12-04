//! Paged Key-Value cache with reference counting and Copy-on-Write (CoW).

use std::fmt;

/// Opaque handle to a physical KV cache page in [`PagedKvPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId(pub usize);

/// Errors returned by paged KV cache operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    OutOfPages,
    InvalidPage(PageId),
    InvalidLength { requested: usize, current: usize },
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvError::OutOfPages => write!(f, "Dreadnought PagedKvPool out of pages"),
            KvError::InvalidPage(id) => write!(f, "invalid KV page id {}", id.0),
            KvError::InvalidLength { requested, current } => {
                write!(f, "invalid truncate length {requested} > current {current}")
            }
        }
    }
}

impl std::error::Error for KvError {}

/// Geometry and capacity configuration for a [`PagedKvPool`].
#[derive(Debug, Clone)]
pub struct PageConfig {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub page_size: usize,
    pub max_pages: usize,
}

impl PageConfig {
    /// Number of `f32` elements per token per layer (`num_kv_heads * head_dim`).
    pub fn kv_stride(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

/// Pluggable page encoding/storage codec (dense FP32 by default, or RotorQuant compressed).
pub trait PageCodec: Clone + std::fmt::Debug {
    type EncodedPage: Clone + std::fmt::Debug;

    fn new_empty(&self, cfg: &PageConfig) -> Self::EncodedPage;
    fn append_token(
        &self,
        page: &mut Self::EncodedPage,
        cfg: &PageConfig,
        layer: usize,
        k: &[f32],
        v: &[f32],
    );
    fn read_layer(
        &self,
        page: &Self::EncodedPage,
        cfg: &PageConfig,
        layer: usize,
        out_k: &mut Vec<f32>,
        out_v: &mut Vec<f32>,
    );
    fn truncate_tokens(&self, page: &mut Self::EncodedPage, cfg: &PageConfig, new_tokens: usize);
}

/// Dense uncompressed FP32 KV page storage.
#[derive(Debug, Clone)]
pub struct DensePage {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// Default uncompressed FP32 [`PageCodec`].
#[derive(Debug, Clone, Default)]
pub struct DensePageCodec;

impl PageCodec for DensePageCodec {
    type EncodedPage = DensePage;

    fn new_empty(&self, cfg: &PageConfig) -> Self::EncodedPage {
        let cap = cfg.page_size * cfg.kv_stride();
        DensePage {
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
        let stride = cfg.kv_stride();
        assert_eq!(k.len(), stride);
        assert_eq!(v.len(), stride);
        page.keys[layer].extend_from_slice(k);
        page.values[layer].extend_from_slice(v);
    }

    fn read_layer(
        &self,
        page: &Self::EncodedPage,
        _cfg: &PageConfig,
        layer: usize,
        out_k: &mut Vec<f32>,
        out_v: &mut Vec<f32>,
    ) {
        out_k.extend_from_slice(&page.keys[layer]);
        out_v.extend_from_slice(&page.values[layer]);
    }

    fn truncate_tokens(&self, page: &mut Self::EncodedPage, cfg: &PageConfig, new_tokens: usize) {
        let target_elems = new_tokens * cfg.kv_stride();
        for layer in 0..cfg.num_layers {
            page.keys[layer].truncate(target_elems);
            page.values[layer].truncate(target_elems);
        }
    }
}

#[derive(Debug, Clone)]
struct PageSlot<P> {
    data: P,
    ref_count: usize,
    num_tokens: usize,
}

/// Pool of fixed-capacity KV pages supporting reference counting and Copy-on-Write.
#[derive(Debug, Clone)]
pub struct PagedKvPool<C: PageCodec = DensePageCodec> {
    cfg: PageConfig,
    codec: C,
    slots: Vec<Option<PageSlot<C::EncodedPage>>>,
    free_list: Vec<PageId>,
    used_pages: usize,
}

impl PagedKvPool<DensePageCodec> {
    /// Creates a dense FP32 paged KV pool.
    pub fn new_dense(cfg: PageConfig) -> Self {
        Self::new_with_codec(cfg, DensePageCodec)
    }
}

impl<C: PageCodec> PagedKvPool<C> {
    /// Creates a paged KV pool backed by a custom [`PageCodec`].
    pub fn new_with_codec(cfg: PageConfig, codec: C) -> Self {
        Self {
            slots: vec![None; cfg.max_pages],
            free_list: (0..cfg.max_pages).rev().map(PageId).collect(),
            cfg,
            codec,
            used_pages: 0,
        }
    }

    /// Returns the pool's configuration.
    pub fn config(&self) -> &PageConfig {
        &self.cfg
    }

    /// Returns a reference to the pool's codec.
    pub fn codec(&self) -> &C {
        &self.codec
    }

    /// Number of currently allocated pages.
    pub fn used_pages(&self) -> usize {
        self.used_pages
    }

    /// Number of free pages remaining in the pool.
    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    /// Allocates a fresh empty page with `ref_count == 1`.
    pub fn alloc_page(&mut self) -> Result<PageId, KvError> {
        let id = self.free_list.pop().ok_or(KvError::OutOfPages)?;
        let data = self.codec.new_empty(&self.cfg);
        self.slots[id.0] = Some(PageSlot {
            data,
            ref_count: 1,
            num_tokens: 0,
        });
        self.used_pages += 1;
        Ok(id)
    }

    /// Increments the reference count for `id`.
    pub fn inc_ref(&mut self, id: PageId) -> Result<(), KvError> {
        let slot = self
            .slots
            .get_mut(id.0)
            .and_then(|s| s.as_mut())
            .ok_or(KvError::InvalidPage(id))?;
        slot.ref_count += 1;
        Ok(())
    }

    /// Decrements the reference count for `id`, freeing it when it reaches zero.
    pub fn dec_ref(&mut self, id: PageId) -> Result<(), KvError> {
        let should_free = {
            let slot = self
                .slots
                .get_mut(id.0)
                .and_then(|s| s.as_mut())
                .ok_or(KvError::InvalidPage(id))?;
            slot.ref_count -= 1;
            slot.ref_count == 0
        };
        if should_free {
            self.slots[id.0] = None;
            self.free_list.push(id);
            self.used_pages -= 1;
        }
        Ok(())
    }

    /// Returns the current reference count of `id` (or `0` if unallocated).
    pub fn ref_count(&self, id: PageId) -> usize {
        self.slots
            .get(id.0)
            .and_then(|s| s.as_ref())
            .map(|s| s.ref_count)
            .unwrap_or(0)
    }

    /// Returns the number of fully committed tokens stored in page `id`.
    pub fn page_num_tokens(&self, id: PageId) -> usize {
        self.slots
            .get(id.0)
            .and_then(|s| s.as_ref())
            .map(|s| s.num_tokens)
            .unwrap_or(0)
    }

    /// Ensures page `id` is exclusively owned (`ref_count == 1`) before mutation.
    ///
    /// If `ref_count > 1`, clones the page into a newly allocated page and decrements `id`'s ref.
    pub fn ensure_writable_cow(&mut self, id: PageId) -> Result<PageId, KvError> {
        let rc = self.ref_count(id);
        if rc == 0 {
            return Err(KvError::InvalidPage(id));
        }
        if rc == 1 {
            return Ok(id);
        }
        let cloned = self.slots[id.0]
            .as_ref()
            .ok_or(KvError::InvalidPage(id))?
            .clone();
        let new_id = self.free_list.pop().ok_or(KvError::OutOfPages)?;
        self.slots[new_id.0] = Some(PageSlot {
            data: cloned.data,
            ref_count: 1,
            num_tokens: cloned.num_tokens,
        });
        self.used_pages += 1;
        self.dec_ref(id)?;
        Ok(new_id)
    }

    /// Iterates over all currently allocated encoded pages.
    pub fn iter_allocated(&self) -> impl Iterator<Item = (PageId, &C::EncodedPage)> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_ref().map(|s| (PageId(i), &s.data)))
    }
}

/// Per-sequence list of KV page handles and sequence length.
#[derive(Debug, Clone, Default)]
pub struct SequenceKvState {
    pages: Vec<PageId>,
    len: usize,
}

impl SequenceKvState {
    /// Creates an empty sequence KV state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a sequence KV state pre-populated with shared prefix pages from RadixCache.
    pub fn from_matched_prefix<C: PageCodec>(
        matched_pages: Vec<PageId>,
        matched_tokens: usize,
        pool: &mut PagedKvPool<C>,
    ) -> Result<Self, KvError> {
        for &pid in &matched_pages {
            pool.inc_ref(pid)?;
        }
        Ok(Self {
            pages: matched_pages,
            len: matched_tokens,
        })
    }

    /// Number of fully committed tokens in this sequence.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the sequence has zero tokens.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the ordered slice of [`PageId`]s backing this sequence.
    pub fn pages(&self) -> &[PageId] {
        &self.pages
    }

    /// Appends one token's K/V for `layer`. Call sequentially for `layer = 0..num_layers`.
    pub fn append_layer_token<C: PageCodec>(
        &mut self,
        pool: &mut PagedKvPool<C>,
        layer: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvError> {
        let page_size = pool.cfg.page_size;
        let num_layers = pool.cfg.num_layers;

        if layer == 0 {
            if self.len % page_size == 0 {
                let new_page = pool.alloc_page()?;
                self.pages.push(new_page);
            } else {
                let last_idx = self.pages.len() - 1;
                let writable = pool.ensure_writable_cow(self.pages[last_idx])?;
                self.pages[last_idx] = writable;
            }
        }

        let tail_id = *self
            .pages
            .last()
            .ok_or(KvError::InvalidLength { requested: 0, current: 0 })?;
        let codec = pool.codec.clone();
        let cfg = pool.cfg.clone();
        let slot = pool.slots[tail_id.0]
            .as_mut()
            .ok_or(KvError::InvalidPage(tail_id))?;
        codec.append_token(&mut slot.data, &cfg, layer, k, v);

        if layer + 1 == num_layers {
            slot.num_tokens += 1;
            self.len += 1;
        }
        Ok(())
    }

    /// Reads all cached K/V vectors for `layer` across the sequence's pages.
    pub fn read_layer<C: PageCodec>(
        &self,
        pool: &PagedKvPool<C>,
        layer: usize,
        out_k: &mut Vec<f32>,
        out_v: &mut Vec<f32>,
    ) {
        out_k.clear();
        out_v.clear();
        for &pid in &self.pages {
            if let Some(slot) = &pool.slots[pid.0] {
                pool.codec
                    .read_layer(&slot.data, &pool.cfg, layer, out_k, out_v);
            }
        }
    }

    /// Truncates the sequence to `new_len` tokens, triggering CoW if the new tail page is shared.
    pub fn truncate<C: PageCodec>(
        &mut self,
        pool: &mut PagedKvPool<C>,
        new_len: usize,
    ) -> Result<(), KvError> {
        if new_len > self.len {
            return Err(KvError::InvalidLength {
                requested: new_len,
                current: self.len,
            });
        }
        if new_len == self.len {
            return Ok(());
        }
        let page_size = pool.cfg.page_size;
        let needed_pages = new_len.div_ceil(page_size);
        while self.pages.len() > needed_pages {
            if let Some(dropped) = self.pages.pop() {
                pool.dec_ref(dropped)?;
            }
        }
        let rem = new_len % page_size;
        if rem != 0 {
            let tail_idx = self.pages.len() - 1;
            let writable = pool.ensure_writable_cow(self.pages[tail_idx])?;
            self.pages[tail_idx] = writable;
            let codec = pool.codec.clone();
            let cfg = pool.cfg.clone();
            if let Some(slot) = pool.slots[writable.0].as_mut() {
                codec.truncate_tokens(&mut slot.data, &cfg, rem);
                slot.num_tokens = rem;
            }
        }
        self.len = new_len;
        Ok(())
    }

    /// Releases all page references owned by this sequence back to `pool`.
    pub fn release_all<C: PageCodec>(&mut self, pool: &mut PagedKvPool<C>) {
        for pid in self.pages.drain(..) {
            let _ = pool.dec_ref(pid);
        }
        self.len = 0;
    }
}

/// Layer-level paged KV interface passed to [`crate::engine::ServingModelBackend`].
pub trait PagedLayerAccess {
    fn num_layers(&self) -> usize;
    fn num_kv_heads(&self) -> usize;
    fn head_dim(&self) -> usize;
    fn seq_len(&self) -> usize;
    fn append_layer_token(&mut self, layer: usize, k: &[f32], v: &[f32]);
    fn read_layer(&self, layer: usize, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>);
    fn truncate(&mut self, new_len: usize);
    fn clear(&mut self);
}

/// Scoped mutable view binding a [`SequenceKvState`] and its [`PagedKvPool`].
pub struct PagedSequenceView<'a, C: PageCodec> {
    pub seq: &'a mut SequenceKvState,
    pub pool: &'a mut PagedKvPool<C>,
}

impl<'a, C: PageCodec> PagedLayerAccess for PagedSequenceView<'a, C> {
    fn num_layers(&self) -> usize {
        self.pool.config().num_layers
    }

    fn num_kv_heads(&self) -> usize {
        self.pool.config().num_kv_heads
    }

    fn head_dim(&self) -> usize {
        self.pool.config().head_dim
    }

    fn seq_len(&self) -> usize {
        self.seq.len()
    }

    fn append_layer_token(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        self.seq
            .append_layer_token(self.pool, layer, k, v)
            .expect("paged KV append failed");
    }

    fn read_layer(&self, layer: usize, out_k: &mut Vec<f32>, out_v: &mut Vec<f32>) {
        self.seq.read_layer(self.pool, layer, out_k, out_v);
    }

    fn truncate(&mut self, new_len: usize) {
        if new_len < self.seq.len() {
            self.seq
                .truncate(self.pool, new_len)
                .expect("paged KV truncate failed");
        }
    }

    fn clear(&mut self) {
        self.seq.release_all(self.pool);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_sequence_view_truncate_and_clear_delegate_correctly() {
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
            view.append_layer_token(0, &[1.0, 2.0], &[3.0, 4.0]);
            view.append_layer_token(0, &[5.0, 6.0], &[7.0, 8.0]);
            view.append_layer_token(0, &[9.0, 10.0], &[11.0, 12.0]);
            assert_eq!(view.seq_len(), 3);

            // Truncating above current length is a safe no-op
            view.truncate(10);
            assert_eq!(view.seq_len(), 3);

            // Truncate down to 1 token
            view.truncate(1);
            assert_eq!(view.seq_len(), 1);
            let mut k = Vec::new();
            let mut v = Vec::new();
            view.read_layer(0, &mut k, &mut v);
            assert_eq!(k, vec![1.0, 2.0]);
            assert_eq!(v, vec![3.0, 4.0]);

            // Clear releases all pages
            view.clear();
            assert_eq!(view.seq_len(), 0);
        }
        assert_eq!(pool.used_pages(), 0);
    }
}
