use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResourceSnapshot {
    pub vm_rss_kib: Option<u64>,
    pub vm_hwm_kib: Option<u64>,
    pub user_cpu_ms: f64,
    pub sys_cpu_ms: f64,
    pub max_rss_kib: u64,
    pub minflt: u64,
    pub majflt: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ResourceDelta {
    pub user_cpu_ms: f64,
    pub sys_cpu_ms: f64,
    pub start_vm_rss_kib: Option<u64>,
    pub end_vm_rss_kib: Option<u64>,
    pub peak_vm_hwm_kib: Option<u64>,
    pub max_rss_kib: u64,
    pub minflt_delta: u64,
    pub majflt_delta: u64,
}

impl ResourceDelta {
    pub fn between(start: &ResourceSnapshot, end: &ResourceSnapshot) -> Self {
        Self {
            user_cpu_ms: (end.user_cpu_ms - start.user_cpu_ms).max(0.0),
            sys_cpu_ms: (end.sys_cpu_ms - start.sys_cpu_ms).max(0.0),
            start_vm_rss_kib: start.vm_rss_kib,
            end_vm_rss_kib: end.vm_rss_kib,
            peak_vm_hwm_kib: end.vm_hwm_kib.or(start.vm_hwm_kib),
            max_rss_kib: end.max_rss_kib.max(start.max_rss_kib),
            minflt_delta: end.minflt.saturating_sub(start.minflt),
            majflt_delta: end.majflt.saturating_sub(start.majflt),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostToolStatus {
    pub name: String,
    pub available: bool,
    pub detail: String,
}

#[cfg(target_os = "linux")]
pub fn capture_resource_snapshot() -> ResourceSnapshot {
    let mut snap = ResourceSnapshot::default();

    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                snap.vm_rss_kib = parse_kib_field(rest);
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                snap.vm_hwm_kib = parse_kib_field(rest);
            }
        }
    }

    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc == 0 {
        let tv_to_ms = |tv: libc::timeval| -> f64 {
            (tv.tv_sec as f64) * 1000.0 + (tv.tv_usec as f64) / 1000.0
        };
        snap.user_cpu_ms = tv_to_ms(usage.ru_utime);
        snap.sys_cpu_ms = tv_to_ms(usage.ru_stime);
        snap.max_rss_kib = usage.ru_maxrss.max(0) as u64;
        snap.minflt = usage.ru_minflt.max(0) as u64;
        snap.majflt = usage.ru_majflt.max(0) as u64;
    }

    snap
}

#[cfg(not(target_os = "linux"))]
pub fn capture_resource_snapshot() -> ResourceSnapshot {
    ResourceSnapshot::default()
}

fn parse_kib_field(raw: &str) -> Option<u64> {
    raw.split_whitespace().next()?.parse::<u64>().ok()
}

fn command_in_path(bin: &str) -> Option<String> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(bin);
        if candidate.is_file() {
            return Some(candidate.display().to_string());
        }
    }
    None
}

/// Checks availability of external host profiling and GPU tools without misreporting broken binaries.
pub fn detect_host_profiling_tools() -> Vec<HostToolStatus> {
    let mut out = Vec::new();
    for tool in [
        "perf",
        "cargo-flamegraph",
        "inferno-flamegraph",
        "samply",
        "valgrind",
    ] {
        match command_in_path(tool) {
            Some(path) => out.push(HostToolStatus {
                name: tool.to_string(),
                available: true,
                detail: format!("found at {path}"),
            }),
            None => out.push(HostToolStatus {
                name: tool.to_string(),
                available: false,
                detail: "not installed in PATH".to_string(),
            }),
        }
    }

    if let Ok(paranoid) = std::fs::read_to_string("/proc/sys/kernel/perf_event_paranoid") {
        let val = paranoid.trim();
        out.push(HostToolStatus {
            name: "perf_event_paranoid".to_string(),
            available: val.parse::<i32>().map(|n| n <= 1).unwrap_or(false),
            detail: format!("kernel setting = {val}"),
        });
    }

    match command_in_path("nvidia-smi") {
        Some(path) => match Command::new(&path).arg("-L").output() {
            Ok(res) if res.status.success() => out.push(HostToolStatus {
                name: "nvidia-smi".to_string(),
                available: true,
                detail: String::from_utf8_lossy(&res.stdout).trim().to_string(),
            }),
            Ok(res) => {
                let err_msg = String::from_utf8_lossy(&res.stderr)
                    .trim()
                    .to_string();
                let out_msg = String::from_utf8_lossy(&res.stdout)
                    .trim()
                    .to_string();
                let combined = if !err_msg.is_empty() { err_msg } else { out_msg };
                out.push(HostToolStatus {
                    name: "nvidia-smi".to_string(),
                    available: false,
                    detail: format!("present at {path} but failed execution: {combined}"),
                });
            }
            Err(e) => out.push(HostToolStatus {
                name: "nvidia-smi".to_string(),
                available: false,
                detail: format!("failed to invoke {path}: {e}"),
            }),
        },
        None => out.push(HostToolStatus {
            name: "nvidia-smi".to_string(),
            available: false,
            detail: "not installed in PATH".to_string(),
        }),
    }

    out
}
