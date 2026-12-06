//! Repository physical line-limit and file inventory checker for Clara.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use serde::{Deserialize, Serialize};

const DEFAULT_MAX_LINES: usize = 499;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FileStatus {
    Ok,
    Violation,
    Excluded,
    Missing,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct FileEntry {
    path: String,
    lines: Option<usize>,
    bytes: Option<u64>,
    status: FileStatus,
    reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct CheckReport {
    root: String,
    max_lines: usize,
    total_files: usize,
    in_scope_files: usize,
    excluded_files: usize,
    missing_files: usize,
    violation_count: usize,
    ignored_authored_warnings: Vec<String>,
    violations: Vec<FileEntry>,
    files: Vec<FileEntry>,
}

struct CliOpts {
    root: Option<PathBuf>,
    max_lines: usize,
    json: bool,
    report_only: bool,
}

fn count_physical_lines(bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count();
    if bytes.last() == Some(&b'\n') {
        newlines
    } else {
        newlines + 1
    }
}

fn is_binary_bytes(bytes: &[u8]) -> bool {
    let check_len = bytes.len().min(8192);
    bytes[..check_len].contains(&0)
}

fn is_authored_extension(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("rs" | "toml" | "sh" | "md" | "json" | "yaml" | "yml" | "sql" | "py" | "ts" | "js")
    )
}

fn is_standard_ignored_container(rel: &str) -> bool {
    rel.split('/').any(|seg| {
        matches!(
            seg,
            "target" | ".git" | "node_modules" | ".venv" | "venv" | "dist" | "build" | "__pycache__"
        )
    })
}

fn exclusion_reason(rel: &str, bytes: &[u8]) -> Option<&'static str> {
    if rel == "Cargo.lock" || rel.ends_with("/Cargo.lock") {
        return Some("excluded_generated_lockfile");
    }
    if is_binary_bytes(bytes) {
        return Some("excluded_binary");
    }
    None
}

fn split_nul_paths(buf: &[u8]) -> Vec<String> {
    buf.split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect()
}

fn walk_dir_fallback(root: &Path, dir: &Path, out: &mut BTreeSet<String>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry {}: {e}", dir.display()))?;
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == ".git" || name_str == "target" {
            continue;
        }
        let meta = fs::symlink_metadata(&path)
            .map_err(|e| format!("stat {}: {e}", path.display()))?;
        if meta.is_dir() {
            walk_dir_fallback(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| format!("strip_prefix {}: {e}", path.display()))?;
            out.insert(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

fn discover_files(root: &Path) -> Result<(Vec<String>, Vec<String>), String> {
    let mut files = BTreeSet::new();
    let mut ignored_authored = BTreeSet::new();

    if root.join(".git").exists() {
        for extra in [
            vec!["ls-files", "-z"],
            vec!["ls-files", "--others", "--exclude-standard", "-z"],
        ] {
            let out = Command::new("git")
                .arg("-C")
                .arg(root)
                .args(&extra)
                .output()
                .map_err(|e| format!("git ls-files failed: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "git ls-files failed with status {}: {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
            for rel in split_nul_paths(&out.stdout) {
                files.insert(rel);
            }
        }
        let ign = Command::new("git")
            .arg("-C")
            .arg(root)
            .args(["ls-files", "--others", "--ignored", "--exclude-standard", "-z"])
            .output()
            .map_err(|e| format!("git ls-files ignored failed: {e}"))?;
        if ign.status.success() {
            for rel in split_nul_paths(&ign.stdout) {
                if !is_standard_ignored_container(&rel) && is_authored_extension(&rel) {
                    ignored_authored.insert(rel);
                }
            }
        }
    } else {
        walk_dir_fallback(root, root, &mut files)?;
    }

    Ok((
        files.into_iter().collect(),
        ignored_authored.into_iter().collect(),
    ))
}

fn evaluate_repo(root: &Path, max_lines: usize) -> Result<CheckReport, String> {
    let (paths, ignored_authored_warnings) = discover_files(root)?;
    let mut files = Vec::with_capacity(paths.len());
    let mut violations = Vec::new();
    let mut in_scope_files = 0usize;
    let mut excluded_files = 0usize;
    let mut missing_files = 0usize;

    for rel in paths {
        let full = root.join(&rel);
        let meta = match fs::symlink_metadata(&full) {
            Ok(m) => m,
            Err(_) => {
                missing_files += 1;
                files.push(FileEntry {
                    path: rel,
                    lines: None,
                    bytes: None,
                    status: FileStatus::Missing,
                    reason: "tracked_or_listed_file_missing_on_disk".into(),
                });
                continue;
            }
        };
        if meta.file_type().is_symlink() {
            excluded_files += 1;
            files.push(FileEntry {
                path: rel,
                lines: None,
                bytes: None,
                status: FileStatus::Excluded,
                reason: "excluded_symlink".into(),
            });
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let bytes = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
        let byte_len = Some(bytes.len() as u64);
        if let Some(reason) = exclusion_reason(&rel, &bytes) {
            excluded_files += 1;
            files.push(FileEntry {
                path: rel,
                lines: None,
                bytes: byte_len,
                status: FileStatus::Excluded,
                reason: reason.into(),
            });
            continue;
        }
        in_scope_files += 1;
        let line_count = count_physical_lines(&bytes);
        let entry = if line_count > max_lines {
            FileEntry {
                path: rel,
                lines: Some(line_count),
                bytes: byte_len,
                status: FileStatus::Violation,
                reason: format!("exceeds_max_lines({max_lines})"),
            }
        } else {
            FileEntry {
                path: rel,
                lines: Some(line_count),
                bytes: byte_len,
                status: FileStatus::Ok,
                reason: "in_scope".into(),
            }
        };
        if entry.status == FileStatus::Violation {
            violations.push(entry.clone());
        }
        files.push(entry);
    }

    Ok(CheckReport {
        root: root.display().to_string(),
        max_lines,
        total_files: files.len(),
        in_scope_files,
        excluded_files,
        missing_files,
        violation_count: violations.len(),
        ignored_authored_warnings,
        violations,
        files,
    })
}

fn default_repo_root() -> PathBuf {
    if let Ok(out) = Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()
    {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return PathBuf::from(s);
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn parse_args(args: &[String]) -> Result<CliOpts, String> {
    let mut opts = CliOpts {
        root: None,
        max_lines: DEFAULT_MAX_LINES,
        json: false,
        report_only: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--root" => {
                let p = args.get(i + 1).ok_or("--root requires a directory path")?;
                opts.root = Some(PathBuf::from(p));
                i += 2;
            }
            "--max-lines" => {
                let raw = args
                    .get(i + 1)
                    .ok_or("--max-lines requires a positive integer")?;
                let n = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-lines '{raw}'"))?;
                if n == 0 {
                    return Err("--max-lines must be >= 1".into());
                }
                opts.max_lines = n;
                i += 2;
            }
            "--json" => {
                opts.json = true;
                i += 1;
            }
            "--report-only" => {
                opts.report_only = true;
                i += 1;
            }
            other => return Err(format!("unknown check_lines option '{other}'")),
        }
    }
    Ok(opts)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let root = opts.root.unwrap_or_else(default_repo_root);
    let report = match evaluate_repo(&root, opts.max_lines) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("check_lines failed: {e}");
            return ExitCode::from(2);
        }
    };
    if opts.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
        );
    } else {
        println!(
            "check_lines root={} max_lines={} total={} in_scope={} excluded={} missing={} violations={}",
            report.root,
            report.max_lines,
            report.total_files,
            report.in_scope_files,
            report.excluded_files,
            report.missing_files,
            report.violation_count
        );
        for v in &report.violations {
            println!("  VIOLATION {:>5} lines  {}", v.lines.unwrap_or(0), v.path);
        }
        for w in &report.ignored_authored_warnings {
            println!("  WARNING ignored authored file: {w}");
        }
    }
    if report.violation_count > 0 && !opts.report_only {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let p = env::temp_dir().join(format!(
            "clara_check_lines_{tag}_{}_{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn physical_line_counts_handle_empty_lf_crlf_and_unterminated_final_line() {
        assert_eq!(count_physical_lines(b""), 0);
        assert_eq!(count_physical_lines(b"a"), 1);
        assert_eq!(count_physical_lines(b"a\n"), 1);
        assert_eq!(count_physical_lines(b"a\r\n"), 1);
        assert_eq!(count_physical_lines(b"a\r\nb"), 2);
        assert_eq!(count_physical_lines(b"a\nb\n"), 2);
    }

    #[test]
    fn enforces_499_pass_500_fail_exclusions_and_git_discovery() {
        let dir = temp_dir("git_boundary");
        let run_git = |args: &[&str]| {
            let st = Command::new("git").arg("-C").arg(&dir).args(args).status().unwrap();
            assert!(st.success(), "git {args:?} failed");
        };
        run_git(&["init", "-q"]);
        run_git(&["config", "user.email", "test@example.com"]);
        run_git(&["config", "user.name", "Test"]);

        let ok_499 = "line\n".repeat(499);
        let bad_500 = "line\n".repeat(500);
        fs::write(dir.join("ok499.rs"), &ok_499).unwrap();
        fs::write(dir.join("bad500.rs"), &bad_500).unwrap();
        fs::write(dir.join("Cargo.lock"), "line\n".repeat(600)).unwrap();
        fs::write(dir.join("asset.bin"), b"\x00PNG\x0d\x0a").unwrap();
        run_git(&["add", "ok499.rs", "Cargo.lock", "asset.bin"]);
        // Keep bad500.rs untracked non-ignored to verify untracked authored discovery.

        let report = evaluate_repo(&dir, DEFAULT_MAX_LINES).unwrap();
        assert_eq!(report.violation_count, 1);
        assert_eq!(report.violations[0].path, "bad500.rs");
        assert_eq!(report.violations[0].lines, Some(500));
        assert_eq!(report.excluded_files, 2);
        assert_eq!(report.in_scope_files, 2);

        let json_str = serde_json::to_string(&report).unwrap();
        let roundtrip: CheckReport = serde_json::from_str(&json_str).unwrap();
        assert_eq!(roundtrip.violation_count, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
