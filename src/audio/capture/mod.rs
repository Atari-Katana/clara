use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("microphone capture failed to start: {0}")]
    StartFailed(String),
    #[error("capture I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("WAV codec error: {0}")]
    Wav(#[from] hound::Error),
    #[error("capture cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VadState {
    Silence,
    Speech,
    EndOfUtterance,
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub energy_threshold: f32,
    pub silence_timeout_ms: u64,
    pub sample_rate: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.015,
            silence_timeout_ms: 900,
            sample_rate: 16_000,
        }
    }
}

pub struct EnergyVad {
    config: VadConfig,
    heard_speech: bool,
    silence_samples: u64,
}

impl EnergyVad {
    pub fn new(config: VadConfig) -> Self {
        Self {
            config,
            heard_speech: false,
            silence_samples: 0,
        }
    }

    pub fn feed(&mut self, samples: &[f32]) -> VadState {
        let rms = compute_rms(samples);
        if rms >= self.config.energy_threshold {
            self.heard_speech = true;
            self.silence_samples = 0;
            VadState::Speech
        } else if self.heard_speech {
            self.silence_samples += samples.len() as u64;
            let silence_ms = (self.silence_samples * 1000) / self.config.sample_rate.max(1) as u64;
            if silence_ms >= self.config.silence_timeout_ms {
                VadState::EndOfUtterance
            } else {
                VadState::Speech
            }
        } else {
            VadState::Silence
        }
    }
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Converts multi-channel interleaved PCM to mono and resamples via linear interpolation.
pub fn normalize_to_16k_mono(samples: &[f32], src_rate: u32, channels: u16) -> Vec<f32> {
    let ch = channels.max(1) as usize;
    let mono: Vec<f32> = if ch == 1 {
        samples.to_vec()
    } else {
        samples
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / ch as f32)
            .collect()
    };
    if src_rate == 16_000 || mono.is_empty() {
        return mono;
    }
    let ratio = src_rate as f64 / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos.floor() as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

pub fn write_wav_f32(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), CaptureError> {
    let spec = WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec)?;
    for &s in samples {
        writer.write_sample(s)?;
    }
    writer.finalize()?;
    Ok(())
}

pub fn read_wav_f32(path: &Path) -> Result<(Vec<f32>, u32, u16), CaptureError> {
    let mut reader = WavReader::open(path)?;
    let spec = reader.spec();
    let samples = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<Vec<f32>, _>>()?,
        SampleFormat::Int => {
            let max_val = (1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|v| v as f32 / max_val.max(1.0)))
                .collect::<Result<Vec<f32>, _>>()?
        }
    };
    Ok((samples, spec.sample_rate, spec.channels))
}

/// Real microphone audio capture using PipeWire/PulseAudio `parec` (16kHz mono float32le)
/// with live RMS telemetry, VAD, and cooperative cancellation.
pub struct AudioCapture {
    cancel_flag: Arc<AtomicBool>,
    latest_rms: Arc<Mutex<f32>>,
}

impl AudioCapture {
    pub fn new() -> Self {
        Self {
            cancel_flag: Arc::new(AtomicBool::new(false)),
            latest_rms: Arc::new(Mutex::new(0.0)),
        }
    }

    pub fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }

    pub fn reset_cancel(&self) {
        self.cancel_flag.store(false, Ordering::SeqCst);
    }

    pub fn current_rms(&self) -> f32 {
        self.latest_rms.lock().map(|g| *g).unwrap_or(0.0)
    }

    /// Captures audio until `cancel()` is called, `max_duration_secs` elapses, or VAD
    /// detects end-of-utterance (when `stop_on_vad_eou` is true).
    pub async fn capture_utterance(
        &self,
        device_id: Option<&str>,
        vad_cfg: VadConfig,
        stop_on_vad_eou: bool,
        max_duration_secs: u64,
    ) -> Result<Vec<f32>, CaptureError> {
        self.reset_cancel();
        let mut cmd = Command::new("parec");
        cmd.args(["--format=float32le", "--rate=16000", "--channels=1"]);
        if let Some(dev) = device_id.filter(|d| !d.trim().is_empty()) {
            cmd.arg("--device").arg(dev);
        }
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| CaptureError::StartFailed(format!("failed to launch parec: {e}")))?;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| CaptureError::StartFailed("missing parec stdout".into()))?;

        let mut buf = [0u8; 4096]; // 1024 f32 samples (~64ms)
        let mut captured = Vec::with_capacity(16_000 * 5);
        let mut vad = EnergyVad::new(vad_cfg);
        let max_samples = (16_000 * max_duration_secs) as usize;
        let deadline = tokio::time::Instant::now()
            + std::time::Duration::from_secs(max_duration_secs.max(1));

        loop {
            if self.cancel_flag.load(Ordering::SeqCst) {
                let _ = child.kill().await;
                return Err(CaptureError::Cancelled);
            }
            if tokio::time::Instant::now() >= deadline || captured.len() >= max_samples {
                break;
            }
            let read_fut = stdout.read(&mut buf);
            match tokio::time::timeout(std::time::Duration::from_millis(120), read_fut).await {
                Ok(Ok(0)) => break,
                Ok(Ok(n)) => {
                    let usable = n - (n % 4);
                    let chunk: Vec<f32> = buf[..usable]
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    let rms = compute_rms(&chunk);
                    if let Ok(mut g) = self.latest_rms.lock() {
                        *g = rms;
                    }
                    let state = vad.feed(&chunk);
                    captured.extend_from_slice(&chunk);
                    if stop_on_vad_eou && state == VadState::EndOfUtterance {
                        break;
                    }
                }
                Ok(Err(e)) => {
                    let _ = child.kill().await;
                    return Err(CaptureError::Io(e));
                }
                Err(_) => {
                    // Timeout slice; re-check cancel flag and deadline
                }
            }
        }

        let _ = child.kill().await;
        if let Ok(mut g) = self.latest_rms.lock() {
            *g = 0.0;
        }
        Ok(captured)
    }
}

impl Default for AudioCapture {
    fn default() -> Self {
        Self::new()
    }
}
