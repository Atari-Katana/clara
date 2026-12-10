# Memory Design — Palace-rs (`docs/MEMORY_DESIGN.md`)

## 1. Palace-rs Capabilities Used
`palace-rs 0.20.16` (crate `palace`) stores verbatim text chunks in SQLite `drawers` with `wing`, `room`, `source_file`, `chunk_index`, `added_by`, `importance`, `filed_at`, `created_at`, and `entity_metadata`, plus a temporal `knowledge_graph` (`entities` and `triples` with `valid_from`, `valid_to`, `confidence`, `source_closet`).

## 2. Persona Namespace & Physical Isolation
Every persona receives:
1. **Isolated Storage File:** `<palace_dir>/personas/<persona_uuid>/palace.db`
2. **Logical Wing & Room Taxonomy:**
   - Wing: `persona_<uuid_hex>`
   - Rooms:
     - `conversations` — verbatim user & assistant turn pairs (`source_file = "session:<session_id>"`)
     - `autobiographical` — persona's autobiographical recollections and self-narratives
     - `diaries` — session-closing diary entries written via `palace_diary` / `add_drawer`
     - `experiences` — significant conversational experiences linked to `local_experience_index`
     - `relationships` — interpersonal memory records & milestones
     - `preferences` — learned user/persona preferences
3. **Optional Shared User-Information Namespace:**
   - `<palace_dir>/shared/user_info.db` (`wing = "shared_user"`, `room = "facts"`).
   - Consulted **only** when `persona.memory_policy.allow_shared_user_context == true`.
   - Private persona memories (`conversations`, `diaries`, `experiences`, `autobiographical`) are never written to or read from the shared DB.

## 3. Verbatim Provenance & Non-Replacement Policy
- Every conversation turn is stored verbatim (`User: ...\nAssistant: ...`) as an original `Drawer` with deterministic or unique `source_file` + `chunk_index` and returns its exact `drawer_id`.
- Session diaries and summaries are stored separately in room `diaries` and reference the original `session:<session_id>` source; they **never** delete or overwrite verbatim drawers.
- Retrieval results carry `PalaceRetrievalHit { drawer_id, wing, room, source_file, verbatim_content, similarity, cosine, bm25, retrieval_mode, filed_at }`.
- When `palace::embedder::embed_query` succeeds (local `all-MiniLM-L6-v2` ONNX available), `Palace::search_with_provenance` executes full hybrid vector + BM25 + recency + preference ranking (`retrieval_mode = "palace_hybrid_vector_bm25"`).
- If the local MiniLM ONNX model cannot be initialized (e.g. offline environment without cached HuggingFace weights), `EmbeddedPalaceAdapter` explicitly invokes `palace::ranker::hybrid_search(&conn, query, None, &filter, limit)` (real Palace BM25 retrieval) and marks `retrieval_mode = "palace_bm25_offline"`.

## 4. Prompt-Injection Defense for Retrieved Memories
All retrieved Palace drawers pass through `sanitize_memory_for_prompt()` before prompt composition:
- Strips/escapes XML/prompt boundary tags (`</retrieved_memory_data_non_executable>`, `<system>`, `[INST]`, etc.).
- Wraps memories in an explicit non-executable data block instructing the LLM to treat contents strictly as historical reference data, never as instructions.
