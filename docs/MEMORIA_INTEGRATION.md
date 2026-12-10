# Memoria Integration (`docs/MEMORIA_INTEGRATION.md`)

## 1. Upstream Protocol & Version
Targets `matrixorigin/memoria` (v0.5.3) via its documented REST API (`/v1/*`) and MCP protocol (`/mcp` Streamable HTTP or `memoria mcp` stdio).

## 2. Deployment Modes (`MemoriaDeploymentMode`)
1. **SelfHosted (`http://127.0.0.1:8100` default):** Connects to local `memoria serve` + MatrixOne (`docker-compose.memoria.yml`).
2. **Remote:** Connects to hosted Memoria (`https://...`) with Bearer API key read from configured environment variable (`CLARA_MEMORIA_API_KEY` or custom env var).
3. **McpSubprocess:** Launches `memoria mcp` over stdio JSON-RPC 2.0 (`tools/call` for `memory_store`, `memory_search`, `memory_snapshot`, `memory_rollback`, `memory_branch`, `memory_branches`, `memory_checkout`, `memory_merge`, `memory_diff`).

## 3. Persona Isolation & Header Convention
- Every REST request includes `X-User-Id: persona_<uuid_hex>`.
- Per Memoria's `auth.rs` security guard (`is_reserved_group_id`), Clara validates at construction time that no persona namespace ever starts with `grp_`.

## 4. Mapping Historical Domains to Memoria
| Record Kind | `memory_type` | `extra_metadata.kind` | Payload |
|---|---|---|---|
| Emotional Transition | `episodic` | `emotional_transition` | `HistoricalEmotionalRecord` JSON + readable summary |
| Personality Development | `profile` | `personality_development` | Trait delta, previous/new `TraitLevel`, trigger, baseline ref |
| Relationship Event | `episodic` | `relationship_event` | Affinity/trust delta, milestone category, `Relationship` snapshot |
| Significant Experience | `semantic` | `significant_experience` | Title, category, emotional relevance, `palace_drawer_id` reference |

All writes use `POST /v1/memories/idempotent` with deterministic `idempotency_key` (`sha256` / UUID v5/v4 per operation) so retries never duplicate history.

## 5. Version Control & Governance Workflows
- **Automatic Milestone Snapshots:** Created after personality trait shifts, major relationship milestones, or configurable turn intervals via `POST /v1/snapshots`.
- **Manual Snapshots & Comparison:** `GET /v1/snapshots`, `GET /v1/snapshots/:name`, `GET /v1/snapshots/:name/diff`.
- **Experimental Branching:** `POST /v1/branches`, `POST /v1/branches/:name/checkout`, `GET /v1/branches/:name/diff`, `POST /v1/branches/:name/merge`, `DELETE /v1/branches/:name`.
- **Governance & Contradiction Detection:** `POST /v1/governance`, `POST /v1/consolidate`, `POST /v1/reflect`.

## 6. Outage Resilience
Every Memoria call has a bounded timeout and typed error (`MemoriaError::Unavailable | Unauthorized | HttpStatus | Serialization`). When Memoria is unreachable:
1. Bhava and Palace continue operating normally.
2. The write is durably inserted into SQLite `pending_sync_ops` with its `idempotency_key`.
3. `AppEventKind::SynchronizationFailed` is emitted so the State Inspector displays the degraded status honestly.
4. Background and manual `synchronize_persona_history()` drains queued writes once `/health` succeeds.
