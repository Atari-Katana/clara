//! Feature-gated integration between `dreadnought` and `dreadnought-core`.

mod kv_adapter;
#[cfg(feature = "dreadnought-rotorquant")]
mod rotorquant;
#[cfg(feature = "dreadnought-spec")]
mod speculative;

pub use kv_adapter::{DreadnoughtServingEngine, PagedKvAdapter};
#[cfg(feature = "dreadnought-rotorquant")]
pub use rotorquant::{RotorQuantPage, RotorQuantPageCodec};

#[cfg(test)]
mod tests;
