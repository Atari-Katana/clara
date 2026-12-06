//! Pure-Rust decoder-only Transformer forward pass (RMSNorm, RoPE, GQA, SwiGLU).

mod config;
mod forward;
mod hf_loader;
mod weights;

pub use config::{
    HfModelMetadata, TransformerConfig, DEFAULT_DRAFT_MODEL_REPO, DEFAULT_MODEL_REPO,
};
pub use weights::{ForwardOutput, TransformerLayerWeights, TransformerModel};

#[cfg(test)]
mod tests;
