//! Hybrid FTS5 BM25 + versioned USearch vector retrieval with Reciprocal Rank Fusion (RRF).

mod hybrid;
mod vector_index;

pub use hybrid::{HybridRetriever, RetrievalFilter, RetrievalReport, RetrievedEvidence};
pub use vector_index::{rebuild_vector_index_atomic, VectorIndex};

use crate::embeddings::EmbedError;
use crate::storage::StorageError;

#[derive(Debug)]
pub enum RetrievalError {
    Storage(StorageError),
    Embed(EmbedError),
    Vector(String),
    IncompatibleVectorSpace { expected: String, found: String },
}

impl std::fmt::Display for RetrievalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RetrievalError::Storage(e) => write!(f, "retrieval storage error: {e}"),
            RetrievalError::Embed(e) => write!(f, "retrieval embedding error: {e}"),
            RetrievalError::Vector(msg) => write!(f, "USearch vector error: {msg}"),
            RetrievalError::IncompatibleVectorSpace { expected, found } => write!(
                f,
                "incompatible vector space: expected '{expected}', found '{found}'"
            ),
        }
    }
}

impl std::error::Error for RetrievalError {}

impl From<StorageError> for RetrievalError {
    fn from(value: StorageError) -> Self {
        RetrievalError::Storage(value)
    }
}

impl From<rusqlite::Error> for RetrievalError {
    fn from(value: rusqlite::Error) -> Self {
        RetrievalError::Storage(StorageError::Sql(value))
    }
}

impl From<EmbedError> for RetrievalError {
    fn from(value: EmbedError) -> Self {
        RetrievalError::Embed(value)
    }
}

#[cfg(test)]
mod tests;
