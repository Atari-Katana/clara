use super::pool::{KvError, PageCodec, PageId, PagedKvPool};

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
        for (i, &pid) in matched_pages.iter().enumerate() {
            if let Err(err) = pool.inc_ref(pid) {
                for &prev in &matched_pages[..i] {
                    let _ = pool.dec_ref(prev);
                }
                return Err(err);
            }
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
            if self.len.is_multiple_of(page_size) {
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
        let rem = new_len % page_size;
        // Prepare writable CoW tail page before mutating self.pages or freeing trailing pages
        // so OutOfPages leaves sequence state completely consistent.
        if rem != 0 {
            let tail_idx = needed_pages - 1;
            let writable = pool.ensure_writable_cow(self.pages[tail_idx])?;
            self.pages[tail_idx] = writable;
            let codec = pool.codec.clone();
            let cfg = pool.cfg.clone();
            if let Some(slot) = pool.slots[writable.0].as_mut() {
                codec.truncate_tokens(&mut slot.data, &cfg, rem);
                slot.num_tokens = rem;
            }
        }
        while self.pages.len() > needed_pages {
            if let Some(dropped) = self.pages.pop() {
                pool.dec_ref(dropped)?;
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
