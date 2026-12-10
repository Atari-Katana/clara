# Data Model & Transactional Storage (`docs/DATA_MODEL.md`)

## 1. Local Transactional SQLite Schema (`clara_state.db`)

All local application state uses `rusqlite 0.43` (bundled SQLite) with:
- `PRAGMA journal_mode = WAL;`
- `PRAGMA foreign_keys = ON;`
- `PRAGMA busy_timeout = 10000;`
- `PRAGMA synchronous = NORMAL;`

### 1.1 Schema Migrations (`schema_migrations`)
| Column | Type | Notes |
|---|---|---|
| `version` | `INTEGER PRIMARY KEY` | Sequential migration number |
| `name` | `TEXT NOT NULL` | Migration identifier |
| `applied_at` | `TEXT NOT NULL` | RFC 3339 UTC timestamp |

### 1.2 Personas (`personas`)
| Column | Type | Notes |
|---|---|---|
| `id` | `TEXT PRIMARY KEY` | Immutable UUID v4 |
| `display_name` | `TEXT NOT NULL` | Validated non-empty display name |
| `description` | `TEXT NOT NULL` | Short description |
| `avatar` | `TEXT NOT NULL` | Avatar icon/path/badge |
| `background` | `TEXT NOT NULL` | Biographical background |
| `system_prompt` | `TEXT NOT NULL` | Core operational prompt |
| `persona_prompt` | `TEXT NOT NULL` | Identity & style prompt |
| `restrictions_prompt` | `TEXT NOT NULL` | Behavioral & safety restrictions |
| `bhava_config_json` | `TEXT NOT NULL` | Initial `PersonalityProfile`, archetype, `IdentityContent` |
| `emotional_config_json` | `TEXT NOT NULL` | Baseline `MoodVector`, sensitivity, decay half-life, regulation, triggers |
| `relationship_config_json` | `TEXT NOT NULL` | Initial affinity, trust, relationship type |
| `memory_policy_json` | `TEXT NOT NULL` | Retention, importance threshold, shared-user-info opt-in, retrieval top-k |
| `palace_namespace` | `TEXT NOT NULL UNIQUE` | `persona_<uuid_hex>` |
| `memoria_namespace` | `TEXT NOT NULL UNIQUE` | `persona_<uuid_hex>` (never `grp_*`) |
| `voice_config_json` | `TEXT NOT NULL` | Kokoro voice ID, rate, volume, TTS enabled, STT overrides |
| `config_version` | `INTEGER NOT NULL DEFAULT 1` | Incremented on config edits |
| `is_active` | `INTEGER NOT NULL DEFAULT 0` | Active persona flag |
| `created_at` | `TEXT NOT NULL` | RFC 3339 UTC |
| `updated_at` | `TEXT NOT NULL` | RFC 3339 UTC |
| `last_activated_at` | `TEXT` | RFC 3339 UTC |

### 1.3 Bhava Canonical Persistence Tables (`SqliteBhavaStore`)
Implements `bhava::store::BhavaStore` keyed by `id = persona_uuid`:
- `bhava_profiles (id TEXT PRIMARY KEY, baseline_data TEXT NOT NULL, current_data TEXT NOT NULL, archetype TEXT, identity_json TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `bhava_emotional_states (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `bhava_mood_histories (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `bhava_mood_snapshots (seq INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT NOT NULL, data TEXT NOT NULL, recorded_at TEXT NOT NULL)`
- `bhava_relationships (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `bhava_spirits (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `bhava_growth_ledgers (id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at TEXT NOT NULL)`

### 1.4 Conversations & Messages
- `conversations (id TEXT PRIMARY KEY, persona_id TEXT NOT NULL REFERENCES personas(id) ON DELETE CASCADE, session_id TEXT NOT NULL, title TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL, ended_at TEXT)`
  - `status` is `'active' | 'clean_closed' | 'interrupted'`.
- `conversation_messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE, persona_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, emotional_snapshot_json TEXT, palace_ref TEXT, memoria_ref TEXT, created_at TEXT NOT NULL)`

### 1.5 Outbox, Idempotency, Audit & Activity Tables
- `pending_sync_ops (id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE, persona_id TEXT NOT NULL, target_subsystem TEXT NOT NULL, op_type TEXT NOT NULL, payload_json TEXT NOT NULL, status TEXT NOT NULL, retry_count INTEGER NOT NULL DEFAULT 0, max_retries INTEGER NOT NULL DEFAULT 8, next_retry_at TEXT NOT NULL, last_error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`
- `idempotency_receipts (idempotency_key TEXT PRIMARY KEY, target_subsystem TEXT NOT NULL, remote_id TEXT NOT NULL, completed_at TEXT NOT NULL)`
- `emotional_transition_audit (event_id TEXT PRIMARY KEY, persona_id TEXT NOT NULL, session_id TEXT NOT NULL, timestamp TEXT NOT NULL, prev_state_ref TEXT NOT NULL, resulting_state_json TEXT NOT NULL, trigger_desc TEXT NOT NULL, classification TEXT NOT NULL, significance REAL NOT NULL, bhava_version TEXT NOT NULL, provenance TEXT NOT NULL, confidence REAL NOT NULL, palace_refs_json TEXT NOT NULL, memoria_id TEXT, sync_status TEXT NOT NULL)`
- `local_experience_index (experience_id TEXT PRIMARY KEY, persona_id TEXT NOT NULL, title TEXT NOT NULL, occurred_at TEXT NOT NULL, category TEXT NOT NULL, description TEXT NOT NULL, emotional_relevance REAL NOT NULL, palace_ref TEXT NOT NULL, memoria_ref TEXT, provenance_json TEXT NOT NULL)`
- `memory_activity_log (id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT NOT NULL, subsystem TEXT NOT NULL, action TEXT NOT NULL, source_ref TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL)`

## 2. Per-Persona Palace SQLite Databases
Each persona owns a dedicated `palace-rs` SQLite database file:
`<palace_data_dir>/personas/<persona_uuid>/palace.db`
Optional shared user-facts database (opt-in via explicit policy):
`<palace_data_dir>/shared/user_info.db`
This enforces physical storage isolation in addition to wing/room namespace scoping.
