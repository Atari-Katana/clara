use std::path::PathBuf;
use std::sync::Arc;

use clara_soul::adapter::{CancellationToken, DreadnoughtInferenceBackend, SharedInferenceScheduler};
use clara_soul::bench::{run_benchmarks, run_throughput_benchmarks};
use clara_soul::config::{resolve_library_dir, PersonaManager, SoulConfig};
use clara_soul::coordinator::{SoulCoordinator, SoulTurnRequest};
use clara_soul::diagnostics::run_diagnostics;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::library::format_capability_matrix;
use clara_soul::memory::MemoryScope;
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("diagnostics");

    let cfg_dir = PathBuf::from("config");
    match cmd {
        "diagnostics" => {
            let report = run_diagnostics(&cfg_dir, None);
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
            if report.has_failures() {
                std::process::exit(1);
            }
        }
        "bench" => {
            let samples = args
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(15);
            let report = run_benchmarks(samples);
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        "throughput" => {
            let samples = args
                .get(1)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(20);
            let report = run_throughput_benchmarks(samples);
            println!("{}", serde_json::to_string_pretty(&report).unwrap());
        }
        "formats" => {
            let matrix = format_capability_matrix();
            println!("{}", serde_json::to_string_pretty(&matrix).unwrap());
        }
        "chat" => {
            let msg = if args.len() > 1 {
                args[1..].join(" ")
            } else {
                "Good evening, Clara. What is our current Dreadnought status?".to_string()
            };
            let cfg = SoulConfig::default();
            let lib_dir = resolve_library_dir(cfg.library_dir.as_deref()).unwrap();
            let store = SoulStore::open_in_memory().unwrap();
            let persona = PersonaManager::load(cfg_dir, &cfg.personality_file, cfg.inline_persona.clone());
            let embedder = Arc::new(LexicalOnlyProvider::new(
                "CLI run without provisioned ONNX dir",
                "chk1",
            ));
            let backend = Arc::new(DreadnoughtInferenceBackend::new(
                RotorQuantMode::Rq3Iso,
                42,
                777,
            ));
            let sched = Arc::new(SharedInferenceScheduler::new(backend));
            let coord = SoulCoordinator::new(cfg, store, persona, embedder, None, sched);
            if lib_dir.exists() {
                let _ = coord.refresh_library(&lib_dir, None);
            }
            let out = coord
                .handle_turn(SoulTurnRequest {
                    session_id: "cli_session".into(),
                    request_id: "cli_req_1".into(),
                    turn_id: "cli_turn_1".into(),
                    user_message: msg,
                    allowed_scopes: vec![MemoryScope::Personal, MemoryScope::Operational],
                    active_project: None,
                    is_nvsr_fiction: false,
                    max_output_tokens: 16,
                    cancellation: CancellationToken::new(),
                    operational_evidence: Vec::new(),
                })
                .unwrap();
            println!("Dreadnought + ClaraSoul reply:\n{}", out.accepted_text);
            println!(
                "Verification status: {} (persona rev={})",
                out.evidence_report.overall_status,
                &out.persona_revision[..12]
            );
        }
        other => {
            eprintln!("Usage: clara-soul [diagnostics|bench [samples]|formats|chat <message>] (unknown: {other})");
            std::process::exit(2);
        }
    }
}
