# Relocation Map (Pre-Refactor -> Modular Structure)

All pre-refactor monolith files were split into cohesive submodules with re-exports in each `mod.rs` to keep public import paths intact. No legacy duplicate tree remains.

## Workspace Root & Scripts

- `launch.sh` (782 lines) -> [`launch.sh`](../../launch.sh) + [`scripts/launch/common.sh`](../../scripts/launch/common.sh), [`model_cmds.sh`](../../scripts/launch/model_cmds.sh), [`dev_cmds.sh`](../../scripts/launch/dev_cmds.sh)

## `dreadnought*` Crates

- `crates/dreadnought-core/src/kv_cache.rs` -> `crates/dreadnought-core/src/kv_cache/{mod.rs, pool.rs, sequence.rs, tests.rs}`
- `crates/dreadnought-rotorquant/src/lib.rs` (599 lines) -> `crates/dreadnought-rotorquant/src/{lib.rs, codebook.rs, iso.rs, planar.rs}`
- `crates/dreadnought-spec/src/eagle3.rs` -> `crates/dreadnought-spec/src/eagle3/{mod.rs, types.rs, verify.rs, draft_head.rs, hf_config.rs, hf_draft.rs, st_codec.rs, st_json.rs, math.rs}`
- `crates/dreadnought/src/model.rs` -> `crates/dreadnought/src/model/{mod.rs, config.rs, forward.rs, weights.rs, hf_loader.rs}`
- `crates/dreadnought/src/safetensors.rs` -> `crates/dreadnought/src/safetensors/{mod.rs, dtype.rs, json.rs, codec.rs, tests.rs}`
- `crates/dreadnought/src/tokenizer.rs` -> `crates/dreadnought/src/tokenizer/{mod.rs, bpe.rs, hf_loader.rs, tests.rs}`
- `crates/dreadnought/src/serving.rs` -> `crates/dreadnought/src/serving/{mod.rs, kv_adapter.rs, rotorquant.rs, speculative.rs, tests.rs}`

## `clara-soul` Library & Binary

- `crates/clara-soul/src/config.rs` -> `config/{mod.rs, settings.rs, paths.rs, persona.rs, tests.rs}`
- `crates/clara-soul/src/download.rs` -> `download/{mod.rs, http.rs, transfer.rs, tests/{mod.rs, recovery_tests.rs}}`
- `crates/clara-soul/src/beacons.rs` -> `beacons/{mod.rs, store.rs, selector.rs}`
- `crates/clara-soul/src/memory.rs` -> `memory/{mod.rs, context.rs, short_term.rs, governor.rs, long_term.rs, corrections.rs, tests/{mod.rs, context_tests.rs, retention_tests.rs}}`
- `crates/clara-soul/src/retrieval.rs` -> `retrieval/{mod.rs, vector_index.rs, hybrid.rs, tests/{mod.rs, vector_tests.rs, hybrid_tests.rs}}`
- `crates/clara-soul/src/embeddings.rs` -> `embeddings/{mod.rs, fastembed_provider.rs, http_provider.rs, fallback.rs, tests/{mod.rs, provider_tests.rs, http_tests.rs}}`
- `crates/clara-soul/src/library.rs` -> `library/{mod.rs, types.rs, ingest_scan.rs, ingest_prep.rs, ingest_publish.rs, extract_pdf_docx.rs, extract_tables_chunk.rs, markup_common.rs, extract_html.rs, extract_odt.rs, watcher.rs, daemon.rs, daemon_worker.rs, tests/{mod.rs, markup_tests.rs, daemon_tests.rs}}`
- `crates/clara-soul/src/verification.rs` -> `verification/{mod.rs, quantities.rs, dates.rs, polarity.rs, operational_types.rs, operational_target.rs, operational_parser.rs, cove.rs, claim_check.rs, report.rs, tests/{mod.rs, unit_date_polarity_tests.rs, operational_tests.rs, operational_edge_tests.rs, cove_tests.rs, cache_tests.rs}}`
- `crates/clara-soul/src/adapter.rs` -> `adapter/{mod.rs, sse.rs, dreadnought.rs, dreadnought_stream.rs, openai.rs, openai_stream.rs, scheduler.rs, tests/{mod.rs, scheduler_tests.rs, sse_tests.rs, dreadnought_tests.rs}}`
- `crates/clara-soul/src/coordinator.rs` -> `coordinator/{mod.rs, turn_prepare.rs, turn_stream.rs, library_ops.rs, tests.rs}`
- `crates/clara-soul/src/diagnostics.rs` -> `diagnostics/{mod.rs, checks.rs, tests.rs}`
- `crates/clara-soul/src/bench.rs` -> `bench/{mod.rs, latency.rs, corpus_latency.rs, throughput.rs, throughput_soul.rs, tests.rs}`
- `crates/clara-soul/src/main.rs` -> thin `main.rs` + `cli/{mod.rs, args.rs, commands.rs, tests.rs}`

## Integration Tests (`crates/clara-soul/tests/`)

- Each `clara_soul_*.rs` monolith became `clara_soul_<suite>/{main.rs, <scenario_submodules>.rs}`, keeping exact integration binary names and `--features test-utils` gating.
