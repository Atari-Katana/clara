//! EAGLE-2/3 speculative decoding draft head, verification, and rollback loop.

mod draft_head;
mod hf_config;
mod hf_draft;
mod math;
mod st_codec;
mod st_json;
mod types;
mod verify;

pub use draft_head::Eagle3DraftHead;
pub use hf_config::Eagle3HfConfig;
pub use hf_draft::Eagle3HfDraftModel;
pub use math::{argmax, softmax};
pub use types::{
    DraftProposal, Eagle3Config, Eagle3DraftModel, SpecTargetBackend, SpeculativeStats,
    VerifyResult, DEFAULT_DRAFT_MODEL_REPO, DEFAULT_TARGET_MODEL_REPO,
};
pub use verify::{run_eagle3_loop, run_eagle3_loop_streaming, verify_drafts};

#[cfg(test)]
mod tests;
