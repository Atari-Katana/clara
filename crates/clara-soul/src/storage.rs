//! Durable SQLite + FTS5 storage and versioned migrations for Clara's soul.

use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, ErrorCode, OptionalExtension, TransactionBehavior};

/// Errors from SQLite / FTS5 persistence operations.
#[derive(Debug)]
pub enum StorageError {
    Sql(rusqlite::Error),
    Migration(String),
    Rejected(String),
}

impl std::fmt::Display for StorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StorageError::Sql(e) => write!(f, "SQLite error: {e}"),
            StorageError::Migration(msg) => write!(f, "migration error: {msg}"),
            StorageError::Rejected(msg) => write!(f, "storage policy rejected: {msg}"),
        }
    }
}

impl std::error::Error for StorageError {}

impl From<rusqlite::Error> for StorageError {
    fn from(value: rusqlite::Error) -> Self {
        StorageError::Sql(value)
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), StorageError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| StorageError::Migration(format!("create parent dir: {e}")))?;
        }
    }
    Ok(())
}

fn is_sqlite_busy(err: &rusqlite::Error) -> bool {
    matches!(
        err,
        rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error {
                code: ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked,
                ..
            },
            _,
        )
    )
}

/// Retries transient SQLite lock contention (`SQLITE_BUSY` / `SQLITE_LOCKED`) that SQLite
/// can return immediately without invoking `busy_timeout` during concurrent WAL setup.
fn retry_on_busy<T>(mut op: impl FnMut() -> Result<T, rusqlite::Error>) -> Result<T, StorageError> {
    let deadline = Instant::now() + Duration::from_millis(5000);
    let mut backoff_ms = 2u64;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err) if is_sqlite_busy(&err) && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(backoff_ms));
                backoff_ms = (backoff_ms * 2).min(25);
            }
            Err(err) => return Err(StorageError::Sql(err)),
        }
    }
}

/// Authoritative SQLite store backing Clara's 4 memory layers, library chunks, beacons, and outbox.
pub struct SoulStore {
    conn: Connection,
}

impl SoulStore {
    /// Opens or creates a durable SQLite database at `path` and runs pending migrations.
    pub fn open(path: &Path) -> Result<Self, StorageError> {
        ensure_parent_dir(path)?;
        let conn = Connection::open(path)?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        retry_on_busy(|| conn.pragma_update(None, "journal_mode", "WAL"))?;
        Self::init_conn(conn)
    }

    /// Opens an in-memory SQLite store (for isolated unit tests).
    pub fn open_in_memory() -> Result<Self, StorageError> {
        let conn = Connection::open_in_memory()?;
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self, StorageError> {
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.busy_timeout(Duration::from_millis(5000))?;
        let mut store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Provides controlled access to the underlying SQLite connection.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Provides mutable access to the underlying SQLite connection for explicit transactions.
    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    /// Current Unix timestamp in seconds.
    pub fn now_secs() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    /// Current schema version recorded in `schema_migrations`.
    pub fn schema_version(&self) -> Result<i64, StorageError> {
        let v: Option<i64> = self
            .conn
            .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| r.get(0))
            .optional()?
            .flatten();
        Ok(v.unwrap_or(0))
    }

    /// Runs nondestructive forward migrations (`v1` core schema, `v2` verification & beacons).
    fn migrate(&mut self) -> Result<(), StorageError> {
        retry_on_busy(|| self.migrate_once())
    }

    fn migrate_once(&mut self) -> Result<(), rusqlite::Error> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at INTEGER NOT NULL
            );",
        )?;

        let current: i64 = tx
            .query_row("SELECT MAX(version) FROM schema_migrations", [], |r| r.get(0))
            .optional()?
            .flatten()
            .unwrap_or(0);

        if current < 1 {
            tx.execute_batch(
                "CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL,
                    active_project TEXT,
                    summary TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id),
                    request_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    status TEXT NOT NULL,
                    persona_revision TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    envelope BLOB NOT NULL,
                    plain_preview TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_turns_session_seq ON turns(session_id, seq);

                CREATE TABLE IF NOT EXISTS current_checkpoints (
                    request_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    source_kind TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    source_revision TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    project TEXT NOT NULL DEFAULT '',
                    observed_at INTEGER NOT NULL,
                    valid_from INTEGER NOT NULL,
                    valid_until INTEGER,
                    verification_status TEXT NOT NULL,
                    superseded_by TEXT,
                    confidence_hint REAL NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'visible',
                    text_content TEXT NOT NULL,
                    envelope BLOB NOT NULL,
                    unavailable_at_source INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_memory_scope ON memory_items(scope, project, superseded_by);

                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                    id UNINDEXED,
                    text_content,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL UNIQUE,
                    format TEXT NOT NULL,
                    current_version INTEGER NOT NULL,
                    content_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    extractor_version TEXT NOT NULL,
                    warnings TEXT NOT NULL DEFAULT '',
                    available_at_source INTEGER NOT NULL DEFAULT 1,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id),
                    doc_version INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    locator_json TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    text_content TEXT NOT NULL,
                    content_hash TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_doc_chunks_doc_ver ON document_chunks(doc_id, doc_version);

                CREATE VIRTUAL TABLE IF NOT EXISTS doc_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    text_content,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS learning_outbox (
                    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    job_kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS forget_manifest (
                    target_key TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    authorized_by TEXT NOT NULL,
                    forgotten_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );",
            )?;
            tx.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (1, ?1)",
                params![Self::now_secs()],
            )?;
        }

        if current < 2 {
            tx.execute_batch(
                "CREATE TABLE IF NOT EXISTS recall_beacons (
                    id TEXT PRIMARY KEY,
                    beacon_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    aliases_json TEXT NOT NULL,
                    cue_text TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'visible',
                    source_refs_json TEXT NOT NULL,
                    trigger_terms_json TEXT NOT NULL,
                    embedding_version TEXT,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    disabled INTEGER NOT NULL DEFAULT 0,
                    priority REAL NOT NULL DEFAULT 1.0,
                    last_activated_at INTEGER NOT NULL DEFAULT 0,
                    expires_at INTEGER,
                    verification_status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verification_reports (
                    turn_id TEXT PRIMARY KEY,
                    mode TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS verification_cache (
                    cache_key TEXT PRIMARY KEY,
                    verdict_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );",
            )?;
            tx.execute(
                "INSERT INTO schema_migrations(version, applied_at) VALUES (2, ?1)",
                params![Self::now_secs()],
            )?;
        }

        tx.commit()?;
        Ok(())
    }

    /// Sets or updates an index metadata key/value entry.
    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), StorageError> {
        self.conn.execute(
            "INSERT INTO index_meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Reads an index metadata value by key.
    pub fn get_meta(&self, key: &str) -> Result<Option<String>, StorageError> {
        let v = self
            .conn
            .query_row(
                "SELECT value FROM index_meta WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(v)
    }

    /// Verifies that FTS5 is functional in this SQLite build.
    pub fn check_fts5_available(&self) -> Result<bool, StorageError> {
        let ok: i64 = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM pragma_compile_options WHERE compile_options LIKE '%FTS5%')",
            [],
            |r| r.get(0),
        )?;
        Ok(ok == 1)
    }
}

/// Escapes arbitrary user text into a safe FTS5 `OR` query of quoted terms.
///
/// Prevents FTS5 operator/syntax injection while retaining exact token matching.
pub fn build_fts5_match_query(raw: &str) -> Option<String> {
    let mut terms = Vec::new();
    let mut curr = String::new();
    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            curr.push(ch);
        } else if !curr.is_empty() {
            terms.push(std::mem::take(&mut curr));
        }
    }
    if !curr.is_empty() {
        terms.push(curr);
    }
    terms.truncate(16);
    if terms.is_empty() {
        None
    } else {
        let quoted: Vec<String> = terms.into_iter().map(|t| format!("\"{t}\"")).collect();
        Some(quoted.join(" OR "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_and_fts5_compile_option_active() {
        let store = SoulStore::open_in_memory().unwrap();
        assert_eq!(store.schema_version().unwrap(), 2);
        assert!(store.check_fts5_available().unwrap());
    }

    #[test]
    fn fts5_query_escaper_neutralizes_operators() {
        let q = build_fts5_match_query("RTX 5060 Ti\" OR (NEAR/2 DROP TABLE);").unwrap();
        assert!(!q.contains("NEAR/2"));
        assert!(q.contains("\"RTX\""));
        assert!(q.contains("\"5060\""));
    }

    #[test]
    fn ensure_parent_dir_handles_bare_relative_empty_and_nested_paths() {
        ensure_parent_dir(Path::new("soul.db")).unwrap();
        ensure_parent_dir(Path::new("")).unwrap();

        let nested_root = std::env::temp_dir().join(format!(
            "clara_storage_parent_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&nested_root);
        let db_file = nested_root.join("sub").join("soul.db");
        ensure_parent_dir(&db_file).unwrap();
        assert!(nested_root.join("sub").is_dir());
        let _ = std::fs::remove_dir_all(&nested_root);
    }

    #[test]
    fn retry_on_busy_retries_transient_busy_and_propagates_other_errors() {
        let mut attempts = 0usize;
        let ok = retry_on_busy(|| {
            attempts += 1;
            if attempts < 3 {
                Err(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_BUSY),
                    Some("database is locked".into()),
                ))
            } else {
                Ok(42usize)
            }
        })
        .unwrap();
        assert_eq!(ok, 42);
        assert_eq!(attempts, 3);

        let err = retry_on_busy::<()>(|| Err(rusqlite::Error::QueryReturnedNoRows)).unwrap_err();
        assert!(matches!(
            err,
            StorageError::Sql(rusqlite::Error::QueryReturnedNoRows)
        ));
    }
}
