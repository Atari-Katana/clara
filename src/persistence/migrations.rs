use chrono::Utc;
use rusqlite::{params, Connection};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum MigrationError {
    #[error("SQLite migration error: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

struct Migration {
    version: i64,
    name: &'static str,
    sql: &'static str,
}

const MIGRATIONS: &[Migration] = &[Migration {
    version: 1,
    name: "001_initial_schema",
    sql: r#"
CREATE TABLE IF NOT EXISTS personas (
    id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    description TEXT NOT NULL,
    avatar TEXT NOT NULL,
    background TEXT NOT NULL,
    system_prompt TEXT NOT NULL,
    persona_prompt TEXT NOT NULL,
    restrictions_prompt TEXT NOT NULL,
    bhava_config_json TEXT NOT NULL,
    emotional_config_json TEXT NOT NULL,
    relationship_config_json TEXT NOT NULL,
    memory_policy_json TEXT NOT NULL,
    palace_namespace TEXT NOT NULL UNIQUE,
    memoria_namespace TEXT NOT NULL UNIQUE,
    voice_config_json TEXT NOT NULL,
    config_version INTEGER NOT NULL DEFAULT 1,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_activated_at TEXT
);

CREATE TABLE IF NOT EXISTS bhava_profiles (
    id TEXT PRIMARY KEY,
    baseline_data TEXT NOT NULL,
    current_data TEXT NOT NULL,
    archetype TEXT NOT NULL,
    identity_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bhava_emotional_states (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bhava_mood_histories (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bhava_mood_snapshots (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    data TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_bhava_snapshots_persona_seq
    ON bhava_mood_snapshots (persona_id, seq);

CREATE TABLE IF NOT EXISTS bhava_relationships (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bhava_spirits (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS bhava_growth_ledgers (
    id TEXT PRIMARY KEY,
    data TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    persona_id TEXT NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
    session_id TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_conversations_persona_started
    ON conversations (persona_id, started_at DESC);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    persona_id TEXT NOT NULL REFERENCES personas(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    emotional_snapshot_json TEXT,
    palace_ref TEXT,
    memoria_ref TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_convo_created
    ON conversation_messages (conversation_id, created_at ASC);

CREATE TABLE IF NOT EXISTS pending_sync_ops (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    persona_id TEXT NOT NULL,
    target_subsystem TEXT NOT NULL,
    op_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 8,
    next_retry_at TEXT NOT NULL,
    last_error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_sync_persona_status
    ON pending_sync_ops (persona_id, status, next_retry_at);

CREATE TABLE IF NOT EXISTS idempotency_receipts (
    idempotency_key TEXT PRIMARY KEY,
    target_subsystem TEXT NOT NULL,
    remote_id TEXT NOT NULL,
    completed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS emotional_transition_audit (
    event_id TEXT PRIMARY KEY,
    persona_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    prev_state_ref TEXT NOT NULL,
    resulting_state_json TEXT NOT NULL,
    trigger_desc TEXT NOT NULL,
    classification TEXT NOT NULL,
    significance REAL NOT NULL,
    bhava_version TEXT NOT NULL,
    provenance TEXT NOT NULL,
    confidence REAL NOT NULL,
    palace_refs_json TEXT NOT NULL,
    memoria_id TEXT,
    sync_status TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emotional_audit_persona_ts
    ON emotional_transition_audit (persona_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS local_experience_index (
    experience_id TEXT PRIMARY KEY,
    persona_id TEXT NOT NULL,
    title TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    category TEXT NOT NULL,
    description TEXT NOT NULL,
    emotional_relevance REAL NOT NULL,
    palace_ref TEXT NOT NULL,
    memoria_ref TEXT,
    provenance_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_experience_persona_ts
    ON local_experience_index (persona_id, occurred_at DESC);

CREATE TABLE IF NOT EXISTS memory_activity_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    persona_id TEXT NOT NULL,
    subsystem TEXT NOT NULL,
    action TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_activity_persona_id
    ON memory_activity_log (persona_id, id DESC);
"#,
}];

pub fn configure_connection(conn: &Connection) -> Result<(), MigrationError> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 10000;
         PRAGMA synchronous = NORMAL;",
    )?;
    Ok(())
}

pub fn run_migrations(conn: &Connection) -> Result<(), MigrationError> {
    configure_connection(conn)?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        );",
    )?;

    for m in MIGRATIONS {
        let applied: i64 = conn.query_row(
            "SELECT COUNT(*) FROM schema_migrations WHERE version = ?1",
            params![m.version],
            |row| row.get(0),
        )?;
        if applied == 0 {
            let tx = conn.unchecked_transaction()?;
            tx.execute_batch(m.sql)?;
            tx.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?1, ?2, ?3)",
                params![m.version, m.name, Utc::now().to_rfc3339()],
            )?;
            tx.commit()?;
        }
    }
    Ok(())
}
