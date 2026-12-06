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
pub(super) struct PageSlot<P> {
    pub(super) data: P,
    pub(super) ref_count: usize,
    pub(super) num_tokens: usize,
}

/// Pool of fixed-capacity KV pages supporting reference counting and Copy-on-Write.
#[derive(Debug, Clone)]
pub struct PagedKvPool<C: PageCodec = DensePageCodec> {
    pub(super) cfg: PageConfig,
    pub(super) codec: C,
    pub(super) slots: Vec<Option<PageSlot<C::EncodedPage>>>,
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
