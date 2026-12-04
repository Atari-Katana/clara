use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clara_soul::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, OpenAiCompatibleConfig,
    OpenAiCompatibleSseBackend, SharedInferenceScheduler, SoulEvent, SoulEventKind,
};
use clara_soul::bench::{run_benchmarks, run_throughput_benchmarks};
use clara_soul::config::{
    resolve_library_dir, InlinePersonaConfig, PersonaManager, SoulConfig,
};
use clara_soul::coordinator::{SoulCoordinator, SoulTurnRequest};
use clara_soul::diagnostics::run_diagnostics;
use clara_soul::embeddings::LexicalOnlyProvider;
use clara_soul::library::format_capability_matrix;
use clara_soul::memory::MemoryScope;
use clara_soul::storage::SoulStore;
use dreadnought_rotorquant::Mode as RotorQuantMode;

fn build_cli_coordinator(
    cfg_dir: PathBuf,
    cfg: SoulConfig,
    backend: Arc<dyn InferenceBackend>,
) -> SoulCoordinator {
    let store = SoulStore::open_in_memory().unwrap();
    let mut persona =
        PersonaManager::load(cfg_dir, &cfg.personality_file, cfg.inline_persona.clone());
    let snap = persona.snapshot();
    let prompt_tokens = backend
        .count_tokens(&snap.chat_prompt)
        .unwrap_or_else(|| snap.chat_prompt.chars().count().div_ceil(4));
    if prompt_tokens > backend.context_window() / 2 {
        persona = PersonaManager::load(
            PathBuf::from(".dreadnought-compact-persona"),
            &cfg.personality_file,
            Some(InlinePersonaConfig {
                name: Some(snap.name),
                biography: Some(snap.biography),
                chat_prompt: Some("You are Clara Pennington.".into()),
                cognitive_prompt: Some(snap.cognitive_prompt),
            }),
        );
    }
    let embedder = Arc::new(LexicalOnlyProvider::new(
        "CLI run without provisioned ONNX or HTTP embedding endpoint",
        "chk1",
    ));
    let sched = Arc::new(SharedInferenceScheduler::new(backend));
    SoulCoordinator::new(cfg, store, persona, embedder, None, sched)
}

fn default_dreadnought_backend() -> Arc<dyn InferenceBackend> {
    Arc::new(DreadnoughtInferenceBackend::new(
        RotorQuantMode::Rq3Iso,
        42,
        777,
    ))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("diagnostics");

    let cfg_dir = PathBuf::from("config");
    match cmd {
        "diagnostics" => {
            let mut model_dir: Option<PathBuf> = None;
            let mut i = 1;
            while i < args.len() {
                if args[i] == "--model-dir" {
                    if let Some(p) = args.get(i + 1) {
                        model_dir = Some(PathBuf::from(p));
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
            let report = run_diagnostics(&cfg_dir, model_dir.as_deref());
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
            let mut stream = false;
            let mut custom_lib_dir: Option<PathBuf> = None;
            let mut base_url: Option<String> = None;
            let mut model_name = "default".to_string();
            let mut msg_parts: Vec<String> = Vec::new();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--stream" => {
                        stream = true;
                        i += 1;
                    }
                    "--library-dir" => {
                        if let Some(p) = args.get(i + 1) {
                            custom_lib_dir = Some(PathBuf::from(p));
                            i += 2;
                        } else {
                            eprintln!("--library-dir requires a path");
                            std::process::exit(2);
                        }
                    }
                    "--base-url" => {
                        if let Some(u) = args.get(i + 1) {
                            base_url = Some(u.clone());
                            i += 2;
                        } else {
                            eprintln!("--base-url requires a URL");
                            std::process::exit(2);
                        }
                    }
                    "--model" => {
                        if let Some(m) = args.get(i + 1) {
                            model_name = m.clone();
                            i += 2;
                        } else {
                            eprintln!("--model requires a model name");
                            std::process::exit(2);
                        }
                    }
                    other => {
                        msg_parts.push(other.to_string());
                        i += 1;
                    }
                }
            }
            let msg = if msg_parts.is_empty() {
                "Good evening, Clara. What is our current Dreadnought status?".to_string()
            } else {
                msg_parts.join(" ")
            };

            let backend: Arc<dyn InferenceBackend> = match base_url {
                Some(url) => Arc::new(
                    OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
                        base_url: url,
                        model: model_name,
                        ..Default::default()
                    })
                    .unwrap_or_else(|e| {
                        eprintln!("Failed to initialize OpenAiCompatibleSseBackend: {e}");
                        std::process::exit(2);
                    }),
                ),
                None => default_dreadnought_backend(),
            };

            let cfg = SoulConfig::default();
            let lib_dir = custom_lib_dir
                .unwrap_or_else(|| resolve_library_dir(cfg.library_dir.as_deref()).unwrap());
            let coord = build_cli_coordinator(cfg_dir, cfg, backend);
            if lib_dir.exists() {
                let _ = coord.refresh_library(&lib_dir, None);
            }

            let req = SoulTurnRequest {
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
            };

            let out = if stream {
                let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel::<SoulEvent>();
                let (voice_tx, mut voice_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
                println!("Dreadnought + ClaraSoul stream:");
                let res = match coord.handle_turn_streaming(req, Some(ev_tx), Some(voice_tx)) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Chat turn failed: {e}");
                        std::process::exit(1);
                    }
                };
                let mut reasoning_notes = Vec::new();
                while let Ok(ev) = ev_rx.try_recv() {
                    match ev.kind {
                        SoulEventKind::TextDelta(delta) => {
                            print!("{delta}");
                            let _ = std::io::stdout().flush();
                        }
                        SoulEventKind::ReasoningMeta(meta) => reasoning_notes.push(meta),
                        _ => {}
                    }
                }
                println!();
                if let Ok(voice) = voice_rx.try_recv() {
                    println!("Voice-eligible accepted chars: {}", voice.len());
                }
                if !reasoning_notes.is_empty() {
                    println!("Reasoning channel: {}", reasoning_notes.join(" | "));
                }
                res
            } else {
                let res = match coord.handle_turn(req) {
                    Ok(r) => r,
                    Err(e) => {
                        eprintln!("Chat turn failed: {e}");
                        std::process::exit(1);
                    }
                };
                println!("Dreadnought + ClaraSoul reply:\n{}", res.accepted_text);
                res
            };

            println!(
                "Verification status: {} (persona rev={}, events={})",
                out.evidence_report.overall_status,
                &out.persona_revision[..12],
                out.events.len()
            );
        }
        "daemon" => {
            let mut custom_lib_dir: Option<PathBuf> = None;
            let mut seconds = 1u64;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--library-dir" => {
                        if let Some(p) = args.get(i + 1) {
                            custom_lib_dir = Some(PathBuf::from(p));
                            i += 2;
                        } else {
                            eprintln!("--library-dir requires a path");
                            std::process::exit(2);
                        }
                    }
                    "--seconds" => {
                        if let Some(s) = args.get(i + 1).and_then(|v| v.parse::<u64>().ok()) {
                            seconds = s;
                            i += 2;
                        } else {
                            eprintln!("--seconds requires an integer");
                            std::process::exit(2);
                        }
                    }
                    other => {
                        eprintln!("Unknown daemon flag: {other}");
                        std::process::exit(2);
                    }
                }
            }

            let cfg = SoulConfig::default();
            let lib_dir = custom_lib_dir
                .unwrap_or_else(|| resolve_library_dir(cfg.library_dir.as_deref()).unwrap());
            let coord = build_cli_coordinator(cfg_dir, cfg, default_dreadnought_backend());
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .unwrap();
            let stats = rt.block_on(async {
                let daemon = coord.start_library_daemon(lib_dir, None).unwrap();
                let _ = daemon.trigger_reconcile().await;
                tokio::time::sleep(Duration::from_secs(seconds.max(1))).await;
                let stats = daemon.stats();
                daemon.shutdown().await;
                stats
            });
            println!("{}", serde_json::to_string_pretty(&stats).unwrap());
        }
        other => {
            eprintln!(
                "Usage: clara-soul [diagnostics [--model-dir <dir>]|bench [samples]|throughput [samples]|formats|chat [--stream] [--base-url <url>] [--model <name>] [--library-dir <dir>] <message>|daemon [--library-dir <dir>] [--seconds <n>]] (unknown: {other})"
            );
            std::process::exit(2);
        }
    }
}
