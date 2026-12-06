use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use clara_soul::adapter::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, OpenAiCompatibleConfig,
    OpenAiCompatibleSseBackend, SoulEvent, SoulEventKind,
};
use clara_soul::bench::{run_benchmarks, run_throughput_benchmarks};
use clara_soul::config::{expand_home_path, resolve_library_dir};
use clara_soul::coordinator::SoulTurnRequest;
use clara_soul::diagnostics::run_diagnostics_with_llm;
use clara_soul::download::{download_hf_repo_blocking, repo_dir_name, DownloadOptions};
use clara_soul::library::format_capability_matrix;
use clara_soul::memory::MemoryScope;

use super::args::{
    parse_bench_samples, parse_chat_args, parse_diagnostics_args, resolve_cli_path,
    resolve_optional_dir_override, validate_download_dirs,
};
use super::{build_cli_coordinator, default_dreadnought_backend, load_cli_config, parse_rotor_mode};

pub(super) fn cmd_diagnostics(cfg_dir: &Path, sub_args: &[String]) -> i32 {
    let (model_dir, llm_dir, draft_dir) = match parse_diagnostics_args(sub_args) {
        Ok(v) => v,
        Err(e) => { eprintln!("{e}"); return 2; }
    };
    let report = run_diagnostics_with_llm(
        cfg_dir,
        model_dir.as_deref(),
        llm_dir.as_deref(),
        draft_dir.as_deref(),
    );
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if report.has_failures() { 1 } else { 0 }
}

pub(super) fn cmd_bench(sub_args: &[String]) -> i32 {
    let samples = match parse_bench_samples(sub_args, 15) {
        Ok(v) => v,
        Err(e) => { eprintln!("{e}"); return 2; }
    };
    let report = run_benchmarks(samples);
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    0
}

pub(super) fn cmd_throughput(sub_args: &[String]) -> i32 {
    let samples = match parse_bench_samples(sub_args, 20) {
        Ok(v) => v,
        Err(e) => { eprintln!("{e}"); return 2; }
    };
    let report = run_throughput_benchmarks(samples);
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    0
}

pub(super) fn cmd_formats(sub_args: &[String]) -> i32 {
    if let Some(extra) = sub_args.first() {
        eprintln!("Unknown formats argument: {extra}");
        return 2;
    }
    let matrix = format_capability_matrix();
    println!("{}", serde_json::to_string_pretty(&matrix).unwrap());
    0
}

pub(super) fn cmd_chat(cfg_dir: PathBuf, sub_args: &[String]) -> i32 {
    let cfg = load_cli_config(&cfg_dir);
    let parsed = match parse_chat_args(sub_args, &cfg.inference.model_repo) {
        Ok(v) => v,
        Err(e) => { eprintln!("{e}"); return 2; }
    };
    let stream = parsed.stream;
    let custom_lib_dir = parsed.custom_lib_dir;
    let base_url = parsed.base_url;
    let model_name = parsed.model_name;
    let llm_dir = parsed.llm_dir;
    let draft_dir = parsed.draft_dir;
    let max_tokens = parsed.max_tokens;
    let msg = parsed.message;

    let resolved_llm_dir =
        match resolve_optional_dir_override(llm_dir, "CLARA_LLM_DIR", cfg.inference.model_dir.as_deref()) {
            Ok(v) => v,
            Err(e) => { eprintln!("Invalid LLM directory configuration: {e}"); return 2; }
        };
    let resolved_draft_dir = match resolve_optional_dir_override(
        draft_dir,
        "CLARA_DRAFT_MODEL_DIR",
        cfg.inference.draft_model_dir.as_deref(),
    ) {
        Ok(v) => v,
        Err(e) => { eprintln!("Invalid draft model directory configuration: {e}"); return 2; }
    };

    let default_max_tokens = if base_url.is_some() || resolved_llm_dir.is_some() {
        64
    } else {
        16
    };
    let rotor_mode = parse_rotor_mode(&cfg.inference.rotorquant_mode);

    let backend: Arc<dyn InferenceBackend> = match base_url {
        Some(url) => match OpenAiCompatibleSseBackend::new(OpenAiCompatibleConfig {
            base_url: url,
            model: model_name,
            ..Default::default()
        }) {
            Ok(b) => Arc::new(b),
            Err(e) => { eprintln!("Failed to initialize OpenAiCompatibleSseBackend: {e}"); return 2; }
        },
        None => match resolved_llm_dir {
            Some(ref dir) => match DreadnoughtInferenceBackend::from_hf_dirs(
                dir,
                resolved_draft_dir.as_deref(),
                rotor_mode,
                777,
            ) {
                Ok(b) => Arc::new(b),
                Err(e) => {
                    eprintln!("Failed to load local HF model dir {}: {e}", dir.display());
                    return 2;
                }
            },
            None => default_dreadnought_backend(rotor_mode),
        },
    };

    let lib_dir = match custom_lib_dir {
        Some(p) => p,
        None => match resolve_library_dir(cfg.library_dir.as_deref()) {
            Ok(p) => p,
            Err(e) => { eprintln!("Failed to resolve library directory: {e}"); return 2; }
        },
    };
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
        max_output_tokens: max_tokens.unwrap_or(default_max_tokens),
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
                return 1;
            }
        };
        let mut reasoning_notes = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            match ev.kind {
                SoulEventKind::TextDelta(delta) => {
                    print!("{delta}");
                    let _ = std::io::stdout().flush();
                }
                SoulEventKind::DraftReplaced(replacement) => {
                    println!("\n[draft replaced]\n{replacement}");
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
                return 1;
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
    println!(
        "Throughput: {:.2} tok/s (prompt={}, gen={}, ttft={:.0}ms, total={:.0}ms, prefix_hits={})",
        out.throughput.decode_tok_s,
        out.throughput.prompt_tokens,
        out.throughput.completion_tokens,
        out.throughput.ttft_ms,
        out.throughput.total_ms,
        out.throughput.prefix_cache_hits
    );
    0
}

pub(super) fn cmd_daemon(cfg_dir: PathBuf, sub_args: &[String]) -> i32 {
    let mut custom_lib_dir: Option<PathBuf> = None;
    let mut seconds = 1u64;
    let mut i = 0;
    while i < sub_args.len() {
        match sub_args[i].as_str() {
            "--library-dir" => {
                if let Some(p) = sub_args.get(i + 1) {
                    custom_lib_dir = Some(match resolve_cli_path(p) {
                        Ok(path) => path,
                        Err(e) => { eprintln!("Invalid --library-dir: {e}"); return 2; }
                    });
                    i += 2;
                } else {
                    eprintln!("--library-dir requires a path");
                    return 2;
                }
            }
            "--seconds" => {
                if let Some(s) = sub_args.get(i + 1).and_then(|v| v.parse::<u64>().ok()) {
                    seconds = s;
                    i += 2;
                } else {
                    eprintln!("--seconds requires an integer");
                    return 2;
                }
            }
            other => {
                eprintln!("Unknown daemon flag: {other}");
                return 2;
            }
        }
    }

    let cfg = load_cli_config(&cfg_dir);
    let lib_dir = match custom_lib_dir {
        Some(p) => p,
        None => match resolve_library_dir(cfg.library_dir.as_deref()) {
            Ok(p) => p,
            Err(e) => { eprintln!("Failed to resolve library directory: {e}"); return 2; }
        },
    };
    let rotor_mode = parse_rotor_mode(&cfg.inference.rotorquant_mode);
    let coord = build_cli_coordinator(cfg_dir, cfg, default_dreadnought_backend(rotor_mode));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let stats = match rt.block_on(async {
        let daemon = coord.start_library_daemon(lib_dir, None)?;
        let _ = daemon.trigger_reconcile().await;
        tokio::time::sleep(Duration::from_secs(seconds.max(1))).await;
        let stats = daemon.stats();
        daemon.shutdown().await;
        Ok::<_, clara_soul::coordinator::SoulError>(stats)
    }) {
        Ok(s) => s,
        Err(e) => { eprintln!("Failed to start library daemon: {e}"); return 1; }
    };
    println!("{}", serde_json::to_string_pretty(&stats).unwrap());
    0
}

pub(super) fn cmd_download(cfg_dir: &Path, sub_args: &[String]) -> i32 {
    let cfg = load_cli_config(cfg_dir);
    let mut target_dir: Option<PathBuf> = None;
    let mut target_repo = cfg.inference.model_repo.clone();
    let mut draft_repo = cfg.inference.draft_model_repo.clone();
    let mut skip_draft = false;

    let mut i = 0;
    while i < sub_args.len() {
        match sub_args[i].as_str() {
            "--target-dir" => {
                if let Some(p) = sub_args.get(i + 1) {
                    target_dir = Some(match resolve_cli_path(p) {
                        Ok(path) => path,
                        Err(e) => { eprintln!("Invalid --target-dir: {e}"); return 2; }
                    });
                    i += 2;
                } else {
                    eprintln!("--target-dir requires a directory path");
                    return 2;
                }
            }
            "--repo" => {
                if let Some(r) = sub_args.get(i + 1) {
                    target_repo = r.clone();
                    i += 2;
                } else {
                    eprintln!("--repo requires a Hugging Face repo ID");
                    return 2;
                }
            }
            "--draft-repo" => {
                if let Some(r) = sub_args.get(i + 1) {
                    draft_repo = r.clone();
                    i += 2;
                } else {
                    eprintln!("--draft-repo requires a Hugging Face repo ID");
                    return 2;
                }
            }
            "--skip-draft" => {
                skip_draft = true;
                i += 1;
            }
            other if !other.starts_with('-') && target_dir.is_none() => {
                target_dir = Some(match resolve_cli_path(other) {
                    Ok(path) => path,
                    Err(e) => { eprintln!("Invalid target directory: {e}"); return 2; }
                });
                i += 1;
            }
            other => {
                eprintln!("Unknown download flag: {other}");
                return 2;
            }
        }
    }

    let base_dir = match target_dir {
        Some(dir) => dir,
        None => match expand_home_path("~/models") {
            Ok(dir) => dir,
            Err(e) => { eprintln!("Failed to resolve default ~/models directory: {e}"); return 2; }
        },
    };
    let opts = DownloadOptions::default();

    let llm_dir = base_dir.join(repo_dir_name(&target_repo));
    let draft_dir = base_dir.join(repo_dir_name(&draft_repo));
    if let Err(e) = validate_download_dirs(&llm_dir, &draft_dir, skip_draft) {
        eprintln!("{e}");
        return 2;
    }
    let llm_report = match download_hf_repo_blocking(&target_repo, &llm_dir, &opts) {
        Ok(r) => r,
        Err(e) => { eprintln!("Download failed for {target_repo}: {e}"); return 1; }
    };

    let draft_report = if skip_draft {
        None
    } else {
        match download_hf_repo_blocking(&draft_repo, &draft_dir, &opts) {
            Ok(r) => Some(r),
            Err(e) => { eprintln!("Download failed for {draft_repo}: {e}"); return 1; }
        }
    };

    println!(
        "Downloaded target model '{}' -> {} (downloaded={}, skipped={}, bytes={})",
        llm_report.repo_id,
        llm_report.local_dir.display(),
        llm_report.files_downloaded,
        llm_report.files_skipped,
        llm_report.total_bytes
    );
    if let Some(ref dr) = draft_report {
        println!(
            "Downloaded draft model  '{}' -> {} (downloaded={}, skipped={}, bytes={})",
            dr.repo_id,
            dr.local_dir.display(),
            dr.files_downloaded,
            dr.files_skipped,
            dr.total_bytes
        );
    }
    println!();
    println!("Launch pure-Rust Dreadnought chat:");
    if draft_report.is_some() {
        println!(
            "  ./launch.sh --release chat --stream --llm-dir \"{}\" --draft-dir \"{}\" \"Hello Clara\"",
            llm_dir.display(),
            draft_dir.display()
        );
    } else {
        println!(
            "  ./launch.sh --release chat --stream --llm-dir \"{}\" \"Hello Clara\"",
            llm_dir.display()
        );
    }
    0
}
