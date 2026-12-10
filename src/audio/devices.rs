use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::process::Command;

#[derive(Debug, Error)]
pub enum AudioDeviceError {
    #[error("audio device enumeration failed: {0}")]
    EnumerationFailed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_input: bool,
    pub state: String,
}

/// Enumerates real PipeWire/PulseAudio input sources and output sinks via `pactl`.
/// Never fabricates devices if the audio daemon is unavailable.
pub async fn list_audio_devices() -> Result<Vec<AudioDeviceInfo>, AudioDeviceError> {
    let mut devices = Vec::new();
    let sources = Command::new("pactl")
        .args(["list", "short", "sources"])
        .output()
        .await
        .map_err(|e| AudioDeviceError::EnumerationFailed(format!("pactl unavailable: {e}")))?;

    if !sources.status.success() {
        return Err(AudioDeviceError::EnumerationFailed(
            String::from_utf8_lossy(&sources.stderr).trim().to_string(),
        ));
    }
    parse_pactl_lines(
        &String::from_utf8_lossy(&sources.stdout),
        true,
        &mut devices,
    );

    let sinks = Command::new("pactl")
        .args(["list", "short", "sinks"])
        .output()
        .await
        .map_err(|e| AudioDeviceError::EnumerationFailed(format!("pactl sinks failed: {e}")))?;
    if sinks.status.success() {
        parse_pactl_lines(&String::from_utf8_lossy(&sinks.stdout), false, &mut devices);
    }

    Ok(devices)
}

fn parse_pactl_lines(stdout: &str, is_input: bool, out: &mut Vec<AudioDeviceInfo>) {
    for line in stdout.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() >= 2 {
            let name = cols[1].trim().to_string();
            let state = cols.last().map(|s| s.trim().to_string()).unwrap_or_default();
            out.push(AudioDeviceInfo {
                id: name.clone(),
                name,
                is_input,
                state,
            });
        }
    }
}
