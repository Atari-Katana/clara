//! Explicit 4-layer memory architecture for Clara's soul:
//! Current memory, Context memory, Short-term memory, and Long-term memory.

mod context;
mod corrections;
mod governor;
mod long_term;
mod short_term;

pub use context::{
    assemble_context, estimate_tokens, ContextBudget, ContextCandidate, ContextManifest,
    ContextMemory, ContextMessage, ContextSelectionTrace, CurrentMemory, TokenCountMode,
    ToolExchange,
};
pub use governor::RetentionGovernor;
pub use long_term::{LongTermMemory, MemoryRecord, MemoryScope, SourceKind};
pub use short_term::{SessionRestore, ShortTermMemory, StoredTurn, TurnStatus};

use crate::codec::CodecError;
use crate::storage::StorageError;

pub(super) const MAX_TURN_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
pub enum MemoryError {
    Storage(StorageError),
    Codec(CodecError),
    Serde(serde_json::Error),
    ContextBudgetExceeded { required: usize, available: usize },
    RetentionDenied(String),
    Rejected(String),
}

impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryError::Storage(e) => write!(f, "memory storage error: {e}"),
            MemoryError::Codec(e) => write!(f, "memory codec error: {e}"),
            MemoryError::Serde(e) => write!(f, "memory serialization error: {e}"),
            MemoryError::ContextBudgetExceeded {
                required,
                available,
            } => write!(
                f,
                "mandatory context ({required} tokens) exceeds available prompt budget ({available} tokens)"
            ),
            MemoryError::RetentionDenied(msg) => write!(f, "retention governor denied: {msg}"),
            MemoryError::Rejected(msg) => write!(f, "memory operation rejected: {msg}"),
        }
    }
}

impl std::error::Error for MemoryError {}

impl From<StorageError> for MemoryError {
    fn from(value: StorageError) -> Self {
        MemoryError::Storage(value)
    }
}

impl From<rusqlite::Error> for MemoryError {
    fn from(value: rusqlite::Error) -> Self {
        MemoryError::Storage(StorageError::Sql(value))
    }
}

impl From<CodecError> for MemoryError {
    fn from(value: CodecError) -> Self {
        MemoryError::Codec(value)
    }
}

impl From<serde_json::Error> for MemoryError {
    fn from(value: serde_json::Error) -> Self {
        MemoryError::Serde(value)
    }
}

#[cfg(test)]
mod tests;
