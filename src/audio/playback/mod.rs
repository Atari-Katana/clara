use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use thiserror::Error;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, Error)]
pub enum PlaybackError {
    #[error("audio playback failed to start: {0}")]
    StartFailed(String),
    #[error("playback I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("playback interrupted")]
    Interrupted,
}

/// Real audio playback via PipeWire/PulseAudio `paplay` (raw 24kHz mono float32le)
/// supporting software volume scaling and immediate interruption.
pub struct AudioPlayback {
    interrupt_flag: Arc<AtomicBool>,
    playing_flag: Arc<AtomicBool>,
}

impl AudioPlayback {
    pub fn new() -> Self {
        Self {
            interrupt_flag: Arc::new(AtomicBool::new(false)),
            playing_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn interrupt(&self) {
        self.interrupt_flag.store(true, Ordering::SeqCst);
    }

    pub fn is_playing(&self) -> bool {
        self.playing_flag.load(Ordering::SeqCst)
    }

    pub async fn play_pcm_f32(
        &self,
        samples: &[f32],
        sample_rate: u32,
        volume: f32,
        device_id: Option<&str>,
    ) -> Result<(), PlaybackError> {
        if samples.is_empty() {
            return Ok(());
        }
        self.interrupt_flag.store(false, Ordering::SeqCst);
        self.playing_flag.store(true, Ordering::SeqCst);

        let vol = volume.clamp(0.0, 2.0);
        let rate_str = sample_rate.to_string();
        let mut cmd = Command::new("paplay");
        cmd.args([
            "--raw",
            "--format=float32le",
            "--channels=1",
            "--rate",
            &rate_str,
        ]);
        if let Some(dev) = device_id.filter(|d| !d.trim().is_empty()) {
            cmd.arg("--device").arg(dev);
        }
        cmd.stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.playing_flag.store(false, Ordering::SeqCst);
                return Err(PlaybackError::StartFailed(format!(
                    "failed to launch paplay: {e}"
                )));
            }
        };

        let mut stdin = match child.stdin.take() {
            Some(s) => s,
            None => {
                self.playing_flag.store(false, Ordering::SeqCst);
                let _ = child.kill().await;
                return Err(PlaybackError::StartFailed("missing paplay stdin".into()));
            }
        };

        // Stream in ~100ms chunks so interrupt() stops playback cleanly within 100ms
        let chunk_samples = (sample_rate as usize / 10).max(512);
        for chunk in samples.chunks(chunk_samples) {
            if self.interrupt_flag.load(Ordering::SeqCst) {
                let _ = child.kill().await;
                self.playing_flag.store(false, Ordering::SeqCst);
                return Err(PlaybackError::Interrupted);
            }
            let mut bytes = Vec::with_capacity(chunk.len() * 4);
            for &s in chunk {
                let scaled = (s * vol).clamp(-1.0, 1.0);
                bytes.extend_from_slice(&scaled.to_le_bytes());
            }
            if let Err(e) = stdin.write_all(&bytes).await {
                let _ = child.kill().await;
                self.playing_flag.store(false, Ordering::SeqCst);
                return Err(PlaybackError::Io(e));
            }
        }
        let _ = stdin.shutdown().await;

        loop {
            if self.interrupt_flag.load(Ordering::SeqCst) {
                let _ = child.kill().await;
                self.playing_flag.store(false, Ordering::SeqCst);
                return Err(PlaybackError::Interrupted);
            }
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => tokio::time::sleep(std::time::Duration::from_millis(40)).await,
                Err(e) => {
                    self.playing_flag.store(false, Ordering::SeqCst);
                    return Err(PlaybackError::Io(e));
                }
            }
        }

        self.playing_flag.store(false, Ordering::SeqCst);
        Ok(())
    }
}

impl Default for AudioPlayback {
    fn default() -> Self {
        Self::new()
    }
}
