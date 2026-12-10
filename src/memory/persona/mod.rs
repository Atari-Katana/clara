use std::path::{Path, PathBuf};
use uuid::Uuid;

pub const ROOM_CONVERSATIONS: &str = "conversations";
pub const ROOM_AUTOBIOGRAPHICAL: &str = "autobiographical";
pub const ROOM_DIARIES: &str = "diaries";
pub const ROOM_EXPERIENCES: &str = "experiences";
pub const ROOM_RELATIONSHIPS: &str = "relationships";
pub const ROOM_PREFERENCES: &str = "preferences";

#[derive(Debug, Clone)]
pub struct PersonaMemoryNamespace {
    pub persona_id: Uuid,
    pub wing: String,
    pub memoria_user_id: String,
    pub palace_db_path: PathBuf,
    pub palace_identity_path: PathBuf,
    pub shared_user_db_path: PathBuf,
}

impl PersonaMemoryNamespace {
    pub fn for_persona(
        palace_root: &Path,
        persona_id: Uuid,
        palace_ns: &str,
        memoria_ns: &str,
    ) -> Self {
        let persona_dir = palace_root.join("personas").join(persona_id.to_string());
        let shared_dir = palace_root.join("shared");
        Self {
            persona_id,
            wing: palace_ns.to_string(),
            memoria_user_id: memoria_ns.to_string(),
            palace_db_path: persona_dir.join("palace.db"),
            palace_identity_path: persona_dir.join("identity.txt"),
            shared_user_db_path: shared_dir.join("user_info.db"),
        }
    }
}
