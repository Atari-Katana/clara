use std::path::{Path, PathBuf};

use clara_soul::profiling::{
    activate_profile_session, compare_bench_reports, detect_host_profiling_tools, ProfileSession,
    ProfilingOptions,
};

use super::args::resolve_cli_path;

/// Extracts `--profile-out <dir>` or `--profile-out=<dir>` anywhere before `--`.
pub(super) fn extract_profile_out_flag(
    args: &[String],
) -> Result<(Option<PathBuf>, Vec<String>), String> {
    let mut profile_dir: Option<PathBuf> = None;
    let mut remaining = Vec::with_capacity(args.len());
    let mut i = 0usize;
    let mut literal_rest = false;

    while i < args.len() {
        let arg = &args[i];
        if literal_rest {
            remaining.push(arg.clone());
            i += 1;
            continue;
        }
        if arg == "--" {
            literal_rest = true;
            remaining.push(arg.clone());
            i += 1;
            continue;
        }
        if let Some(raw_dir) = arg.strip_prefix("--profile-out=") {
            profile_dir = Some(resolve_cli_path(raw_dir)?);
            i += 1;
            continue;
        }
        if arg == "--profile-out" {
            let next = args
                .get(i + 1)
                .ok_or_else(|| "--profile-out requires a directory path".to_string())?;
            profile_dir = Some(resolve_cli_path(next)?);
            i += 2;
            continue;
        }
        remaining.push(arg.clone());
        i += 1;
    }

    Ok((profile_dir, remaining))
}

/// Starts an opt-in profiling session when `--profile-out` or `CLARA_PROFILE_DIR` is active.
pub(super) fn start_cli_profile_session(
    cli_dir: Option<PathBuf>,
    workload_label: &str,
) -> Option<ProfileSession> {
    let opts = cli_dir
        .map(|dir| ProfilingOptions::new(dir, workload_label))
        .or_else(|| ProfilingOptions::from_env(workload_label))?;
    Some(activate_profile_session(opts))
}

/// Explicitly flushes the profiling session before process exit, logging errors only to `stderr`.
pub(super) fn finish_cli_profile_session(session: &mut Option<ProfileSession>) {
    if let Some(ref mut active) = session {
        if let Err(err) = active.flush_and_finish() {
            eprintln!("Warning: failed to flush profiling artifacts: {err}");
        }
    }
}

/// Prints detected external profiling tool availability as JSON on `stdout`.
pub(super) fn cmd_profile_tools(sub_args: &[String]) -> i32 {
    if let Some(extra) = sub_args.first() {
        eprintln!("Unknown profile-tools argument: {extra}");
        return 2;
    }
    let tools = detect_host_profiling_tools();
    println!("{}", serde_json::to_string_pretty(&tools).unwrap());
    0
}

/// Compares two `bench` or `throughput` JSON reports and prints the diff table on `stdout`.
pub(super) fn cmd_profile_compare(sub_args: &[String]) -> i32 {
    if sub_args.len() != 2 {
        eprintln!("Usage: clara-soul profile-compare <base.json> <candidate.json>");
        return 2;
    }
    let base_path = Path::new(&sub_args[0]);
    let cand_path = Path::new(&sub_args[1]);
    match compare_bench_reports(base_path, cand_path) {
        Ok(report) => {
            println!("{report}");
            0
        }
        Err(err) => {
            eprintln!("Failed to compare reports: {err}");
            1
        }
    }
}
