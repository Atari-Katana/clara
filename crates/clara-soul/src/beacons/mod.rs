//! Compact, source-backed context recall cues (`RecallBeacon`).
//!
//! Note: These are durable application-layer retrieval cues compatible with Clara's existing
//! models, not internal transformer activation compression.

mod selector;
mod store;

use serde::{Deserialize, Serialize};

use crate::memory::MemoryScope;
use crate::storage::StorageError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BeaconSourceRef {
    pub source_id: String,
    pub source_revision: String,
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RecallBeacon {
    pub id: String,
    pub beacon_type: String,
    pub title: String,
    pub aliases: Vec<String>,
    pub cue_text: String,
    pub scope: MemoryScope,
    pub visibility: String,
    pub source_refs: Vec<BeaconSourceRef>,
    pub trigger_terms: Vec<String>,
    pub embedding_version: Option<String>,
    pub pinned: bool,
    pub disabled: bool,
    pub priority: f64,
    pub last_activated_at: i64,
    pub expires_at: Option<i64>,
    pub verification_status: String,
}

#[derive(Debug)]
pub enum BeaconError {
    Storage(StorageError),
    MissingSourceReference(String),
    Rejected(String),
}

impl std::fmt::Display for BeaconError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BeaconError::Storage(e) => write!(f, "beacon storage error: {e}"),
            BeaconError::MissingSourceReference(msg) => {
                write!(f, "beacon missing valid backing source reference: {msg}")
            }
            BeaconError::Rejected(msg) => write!(f, "beacon rejected: {msg}"),
        }
    }
}

impl std::error::Error for BeaconError {}

impl From<StorageError> for BeaconError {
    fn from(value: StorageError) -> Self {
        BeaconError::Storage(value)
    }
}

impl From<rusqlite::Error> for BeaconError {
    fn from(value: rusqlite::Error) -> Self {
        BeaconError::Storage(StorageError::Sql(value))
    }
}

pub struct BeaconStore;
