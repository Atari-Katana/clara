use rusqlite::{params, OptionalExtension};
use serde::{Deserialize, Serialize};

use crate::codec::decode_record;
use crate::storage::SoulStore;

use super::context::CurrentMemory;
use super::{MemoryError, MAX_TURN_BYTES};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum TurnStatus {
    AcceptedUser,
    AcceptedAssistant,
    InterruptedReply,
    RejectedDraft,
}

impl TurnStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            TurnStatus::AcceptedUser => "accepted_user",
            TurnStatus::AcceptedAssistant => "accepted_assistant",
            TurnStatus::InterruptedReply => "interrupted_reply",
            TurnStatus::RejectedDraft => "rejected_draft",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s {
            "accepted_user" => TurnStatus::AcceptedUser,
            "accepted_assistant" => TurnStatus::AcceptedAssistant,
            "interrupted_reply" => TurnStatus::InterruptedReply,
            _ => TurnStatus::RejectedDraft,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StoredTurn {
    pub turn_id: String,
    pub session_id: String,
    pub request_id: String,
    pub seq: i64,
    pub role: String,
    pub status: TurnStatus,
    pub persona_revision: String,
    pub created_at: i64,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct SessionRestore {
    pub session_id: String,
    pub recent_turns: Vec<StoredTurn>,
    pub interrupted_turns: Vec<StoredTurn>,
    pub open_checkpoints: Vec<CurrentMemory>,
}

/// Short-term durable conversation manager with bounded paged loading.
pub struct ShortTermMemory;

impl ShortTermMemory {
    pub fn ensure_session(
        store: &SoulStore,
        session_id: &str,
        active_project: Option<&str>,
    ) -> Result<(), MemoryError> {
        let now = SoulStore::now_secs();
        store.conn().execute(
            "INSERT INTO sessions(session_id, created_at, updated_at, active_project)
             VALUES (?1, ?2, ?2, ?3)
             ON CONFLICT(session_id) DO UPDATE SET
               updated_at = excluded.updated_at,
               active_project = COALESCE(excluded.active_project, sessions.active_project)",
            params![session_id, now, active_project],
        )?;
        Ok(())
    }

    /// Pages up to `limit` turns strictly older than `before_seq` (or latest if `None`)
    /// without decompressing the entire archive.
    pub fn page_turns(
        store: &SoulStore,
        session_id: &str,
        before_seq: Option<i64>,
        limit: usize,
    ) -> Result<Vec<StoredTurn>, MemoryError> {
        let _span = tracing::info_span!(
            target: "clara_soul::memory",
            "memory.page_turns",
            limit = limit
        )
        .entered();
        if limit == 0 {
            return Ok(Vec::new());
        }
        let ceiling = before_seq.unwrap_or(i64::MAX);
        let clamped_limit = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = store.conn().prepare(
            "SELECT turn_id, session_id, request_id, seq, role, status, persona_revision, created_at, envelope
             FROM turns
             WHERE session_id = ?1 AND seq < ?2
             ORDER BY seq DESC
             LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![session_id, ceiling, clamped_limit], |r| {
            let env: Vec<u8> = r.get(8)?;
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
                r.get::<_, i64>(7)?,
                env,
            ))
        })?;

        let mut turns = Vec::new();
        for row in rows {
            let (turn_id, sid, req_id, seq, role, status_s, persona_rev, created_at, env) = row?;
            let (dec, _) = decode_record(&env, MAX_TURN_BYTES)?;
            let content = String::from_utf8_lossy(&dec.payload).into_owned();
            turns.push(StoredTurn {
                turn_id,
                session_id: sid,
                request_id: req_id,
                seq,
                role,
                status: TurnStatus::from_str(&status_s),
                persona_revision: persona_rev,
                created_at,
                content,
            });
        }
        turns.reverse();
        Ok(turns)
    }

    /// Restores the most recent session, recent accepted turns, labeled interrupted replies,
    /// and active work checkpoints on startup. Never replays past tool calls.
    pub fn restore_latest_session(
        store: &SoulStore,
        limit: usize,
    ) -> Result<Option<SessionRestore>, MemoryError> {
        let latest: Option<String> = store
            .conn()
            .query_row(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let Some(session_id) = latest else {
            return Ok(None);
        };

        let all_recent = Self::page_turns(store, &session_id, None, limit)?;
        let mut recent_turns = Vec::new();
        let mut interrupted_turns = Vec::new();
        for t in all_recent {
            match t.status {
                TurnStatus::AcceptedUser | TurnStatus::AcceptedAssistant => recent_turns.push(t),
                TurnStatus::InterruptedReply => interrupted_turns.push(t),
                TurnStatus::RejectedDraft => {}
            }
        }

        let mut cp_stmt = store.conn().prepare(
            "SELECT state_json FROM current_checkpoints WHERE session_id = ?1 ORDER BY updated_at DESC",
        )?;
        let mut open_checkpoints = Vec::new();
        let cp_rows = cp_stmt.query_map(params![session_id], |r| r.get::<_, String>(0))?;
        for row in cp_rows {
            let json = row?;
            let cp: CurrentMemory = serde_json::from_str(&json)?;
            open_checkpoints.push(cp);
        }

        Ok(Some(SessionRestore {
            session_id,
            recent_turns,
            interrupted_turns,
            open_checkpoints,
        }))
    }
}
