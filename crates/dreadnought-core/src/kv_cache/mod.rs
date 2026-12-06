//! Paged Key-Value cache with reference counting and Copy-on-Write (CoW).

mod pool;
mod sequence;

pub use pool::{
    DensePage, DensePageCodec, KvError, PageCodec, PageConfig, PageId, PagedKvPool,
};
pub use sequence::{PagedLayerAccess, PagedSequenceView, SequenceKvState};

#[cfg(test)]
mod tests;
