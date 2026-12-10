use bhava::archetype::{CosmicArchetype, IdentityContent};
use bhava::error::{BhavaError, Result as BhavaResult};
use bhava::growth::GrowthLedger;
use bhava::mood::{EmotionalState, MoodHistory, MoodSnapshot};
use bhava::relationship::RelationshipGraph;
use bhava::spirit::Spirit;
use bhava::store::BhavaStore;
use bhava::traits::PersonalityProfile;
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use std::sync::{Arc, Mutex};

/// Implements `bhava::store::BhavaStore` on top of Clara's unified `rusqlite 0.43`
/// transactional SQLite connection, plus persistence for baseline profiles,
/// identity layers, and `GrowthLedger`.
pub struct SqliteBhavaStore {
    conn: Arc<Mutex<Connection>>,
}

impl SqliteBhavaStore {
    pub fn new(conn: Arc<Mutex<Connection>>) -> Self {
        Self { conn }
    }

    fn lock(&self) -> BhavaResult<std::sync::MutexGuard<'_, Connection>> {
        self.conn
            .lock()
            .map_err(|_| BhavaError::Storage("SQLite mutex poisoned".into()))
    }

    pub fn save_profile_with_baseline(
        &self,
        id: &str,
        baseline: &PersonalityProfile,
        current: &PersonalityProfile,
        archetype: CosmicArchetype,
        identity: &IdentityContent,
    ) -> BhavaResult<()> {
        let conn = self.lock()?;
        let base_json = serde_json::to_string(baseline)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let curr_json = serde_json::to_string(current)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let arch_str = serde_json::to_string(&archetype)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let ident_json = serde_json::to_string(identity)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_profiles (id, baseline_data, current_data, archetype, identity_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
                baseline_data = excluded.baseline_data,
                current_data = excluded.current_data,
                archetype = excluded.archetype,
                identity_json = excluded.identity_json,
                updated_at = excluded.updated_at",
            params![id, base_json, curr_json, arch_str, ident_json, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn load_baseline_profile(&self, id: &str) -> Option<PersonalityProfile> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT baseline_data FROM bhava_profiles WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }

    pub fn load_archetype_and_identity(
        &self,
        id: &str,
    ) -> Option<(CosmicArchetype, IdentityContent)> {
        let conn = self.conn.lock().ok()?;
        let (arch_s, ident_s): (String, String) = conn
            .query_row(
                "SELECT archetype, identity_json FROM bhava_profiles WHERE id = ?1",
                params![id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()
            .ok()??;
        let arch: CosmicArchetype = serde_json::from_str(&arch_s).ok()?;
        let ident: IdentityContent = serde_json::from_str(&ident_s).ok()?;
        Some((arch, ident))
    }

    pub fn save_growth_ledger(&self, id: &str, ledger: &GrowthLedger) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(ledger)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_growth_ledgers (id, data, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
            params![id, data, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    pub fn load_growth_ledger(&self, id: &str) -> Option<GrowthLedger> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT data FROM bhava_growth_ledgers WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }
}

impl BhavaStore for SqliteBhavaStore {
    fn save_profile(&self, id: &str, profile: &PersonalityProfile) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(profile)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let existing_base: Option<String> = conn
            .query_row(
                "SELECT baseline_data FROM bhava_profiles WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let base = existing_base.unwrap_or_else(|| data.clone());
        let arch = serde_json::to_string(&CosmicArchetype::TheOne)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        let ident = serde_json::to_string(&IdentityContent::default())
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_profiles (id, baseline_data, current_data, archetype, identity_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
                current_data = excluded.current_data,
                updated_at = excluded.updated_at",
            params![id, base, data, arch, ident, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_profile(&self, id: &str) -> Option<PersonalityProfile> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT current_data FROM bhava_profiles WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }

    fn delete_profile(&self, id: &str) -> BhavaResult<bool> {
        let conn = self.lock()?;
        let affected = conn
            .execute("DELETE FROM bhava_profiles WHERE id = ?1", params![id])
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(affected > 0)
    }

    fn list_profile_ids(&self) -> Vec<String> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) = conn.prepare("SELECT id FROM bhava_profiles ORDER BY id ASC") else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) else {
            return Vec::new();
        };
        rows.filter_map(|r| r.ok()).collect()
    }

    fn save_emotional_state(&self, id: &str, state: &EmotionalState) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(state)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_emotional_states (id, data, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
            params![id, data, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_emotional_state(&self, id: &str) -> Option<EmotionalState> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT data FROM bhava_emotional_states WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }

    fn save_mood_history(&self, id: &str, history: &MoodHistory) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(history)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_mood_histories (id, data, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
            params![id, data, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_mood_history(&self, id: &str) -> Option<MoodHistory> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT data FROM bhava_mood_histories WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }

    fn append_snapshot(&self, id: &str, snapshot: &MoodSnapshot) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(snapshot)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_mood_snapshots (persona_id, data, recorded_at) VALUES (?1, ?2, ?3)",
            params![id, data, snapshot.timestamp.to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_snapshots(&self, id: &str, limit: usize) -> Vec<MoodSnapshot> {
        let Ok(conn) = self.conn.lock() else {
            return Vec::new();
        };
        let Ok(mut stmt) = conn.prepare(
            "SELECT data FROM (
                SELECT seq, data FROM bhava_mood_snapshots WHERE persona_id = ?1 ORDER BY seq DESC LIMIT ?2
             ) ORDER BY seq ASC",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![id, limit as i64], |r| r.get::<_, String>(0)) else {
            return Vec::new();
        };
        rows.filter_map(|r| r.ok())
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect()
    }

    fn save_relationships(&self, id: &str, graph: &RelationshipGraph) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(graph)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_relationships (id, data, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
            params![id, data, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_relationships(&self, id: &str) -> Option<RelationshipGraph> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT data FROM bhava_relationships WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }

    fn save_spirit(&self, id: &str, spirit: &Spirit) -> BhavaResult<()> {
        let conn = self.lock()?;
        let data = serde_json::to_string(spirit)
            .map_err(|e| BhavaError::Storage(e.to_string()))?;
        conn.execute(
            "INSERT INTO bhava_spirits (id, data, updated_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(id) DO UPDATE SET data = excluded.data, updated_at = excluded.updated_at",
            params![id, data, Utc::now().to_rfc3339()],
        )
        .map_err(|e| BhavaError::Storage(e.to_string()))?;
        Ok(())
    }

    fn load_spirit(&self, id: &str) -> Option<Spirit> {
        let conn = self.conn.lock().ok()?;
        let data: String = conn
            .query_row(
                "SELECT data FROM bhava_spirits WHERE id = ?1",
                params![id],
                |r| r.get(0),
            )
            .optional()
            .ok()??;
        serde_json::from_str(&data).ok()
    }
}
