use std::path::PathBuf;

use clara_soul::adapter::SoulEvent;
use clara_soul::coordinator::SoulTurnOutcome;
use clara_soul::library::LibraryDaemonStats;
use serde::{Deserialize, Serialize};

/// Launch and connection parameters for Clara's GPUI desktop runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuiLaunchConfig {
    pub config_dir: PathBuf,
    pub db_path: PathBuf,
    pub library_dir: PathBuf,
    pub llm_dir: Option<PathBuf>,
    pub draft_dir: Option<PathBuf>,
    pub base_url: Option<String>,
    pub model_name: String,
    pub max_output_tokens: usize,
    pub profile_out: Option<PathBuf>,
}

/// Honest runtime description of the active inference backend.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendDescriptor {
    pub kind: String,
    pub detail: String,
    pub context_window: usize,
}

/// Summary row for a persisted conversation session in SQLite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub session_id: String,
    pub updated_at: i64,
    pub active_project: Option<String>,
    pub turn_count: usize,
    pub preview: String,
}

/// Persisted long-term memory row inspected in the Memory view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryItemSummary {
    pub id: String,
    pub source_kind: String,
    pub scope: String,
    pub visibility: String,
    pub verification_status: String,
    pub text_content: String,
    pub superseded_by: Option<String>,
    pub observed_at: i64,
}

/// Incremental update streamed from the background coordinator worker to GPUI.
#[derive(Debug, Clone)]
pub enum TurnStreamUpdate {
    Event(SoulEvent),
    Finished(Box<Result<SoulTurnOutcome, String>>),
}

/// Current live status of Clara's background `LibraryDaemon`.
#[derive(Debug, Clone, Default)]
pub struct DaemonUiStatus {
    pub running: bool,
    pub stats: LibraryDaemonStats,
}
