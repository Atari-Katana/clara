use crate::core::state::{SubsystemHealth, SubsystemKind};
use async_trait::async_trait;
use kokoro_micro::TtsEngine;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

pub const KOKORO_SAMPLE_RATE: u32 = 24_000;

#[derive(Debug, Error)]
pub enum TtsError {
    #[error("Kokoro ONNX model not loaded or unavailable: {0}")]
    ModelUnavailable(String),
    #[error("Kokoro synthesis failed: {0}")]
    SynthesisFailed(String),
    #[error("TTS synthesis cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoicePreset {
    pub name: &'static str,
    pub voice_id: &'static str,
    pub rate: f32,
    pub description: &'static str,
}

pub const DEFAULT_VOICE_PRESETS: &[VoicePreset] = &[
    VoicePreset {
        name: "Natural Warm",
        voice_id: "af_heart",
        rate: 1.0,
        description: "Warm American English female voice",
    },
    VoicePreset {
        name: "Crisp Clear",
        voice_id: "af_sky",
        rate: 1.0,
        description: "Clear, bright American English female voice",
    },
    VoicePreset {
        name: "Calm British",
        voice_id: "bf_emma",
        rate: 0.96,
        description: "Measured British English female voice",
    },
    VoicePreset {
        name: "Grounded Mentor",
        voice_id: "am_michael",
        rate: 0.95,
        description: "Steady American English male voice",
    },
    VoicePreset {
        name: "Analytical British",
        voice_id: "bm_george",
        rate: 1.0,
        description: "Articulate British English male voice",
    },
];

#[derive(Debug, Clone)]
pub struct SynthesizedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub voice: String,
}

#[async_trait]
pub trait TtsBackend: Send + Sync {
    async fn health_check(&self) -> SubsystemHealth;
    async fn ensure_loaded(&self, allow_download: bool) -> Result<(), TtsError>;
    async fn list_voices(&self) -> Vec<String>;
    async fn synthesize(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        gain: f32,
    ) -> Result<SynthesizedAudio, TtsError>;
    fn cancel(&self);
}

pub struct KokoroTtsEngine {
    model_path: Mutex<Option<PathBuf>>,
    voices_path: Mutex<Option<PathBuf>>,
    engine: Arc<Mutex<Option<Arc<TtsEngine>>>>,
    cancel_flag: AtomicBool,
}

impl KokoroTtsEngine {
    pub fn new(model_path: Option<PathBuf>, voices_path: Option<PathBuf>) -> Self {
        Self {
            model_path: Mutex::new(model_path),
            voices_path: Mutex::new(voices_path),
            engine: Arc::new(Mutex::new(None)),
            cancel_flag: AtomicBool::new(false),
        }
    }

    pub fn update_paths(&self, model_path: Option<PathBuf>, voices_path: Option<PathBuf>) {
        if let Ok(mut g) = self.model_path.lock() {
            *g = model_path;
        }
        if let Ok(mut g) = self.voices_path.lock() {
            *g = voices_path;
        }
        if let Ok(mut g) = self.engine.lock() {
            *g = None;
        }
    }

    fn configured_paths(&self) -> (Option<PathBuf>, Option<PathBuf>) {
        let m = self.model_path.lock().ok().and_then(|g| g.clone());
        let v = self.voices_path.lock().ok().and_then(|g| g.clone());
        (m, v)
    }

    fn default_cache_files_present() -> Option<(PathBuf, PathBuf)> {
        let dirs = directories::ProjectDirs::from("", "", "kokoro-micro")
            .or_else(|| directories::ProjectDirs::from("ai", "clara", "Clara"))?;
        let m = dirs.cache_dir().join("0.onnx");
        let v = dirs.cache_dir().join("0.bin");
        if m.exists() && v.exists() {
            Some((m, v))
        } else {
            None
        }
    }
}

#[async_trait]
impl TtsBackend for KokoroTtsEngine {
    async fn health_check(&self) -> SubsystemHealth {
        if let Ok(g) = self.engine.lock()
            && let Some(eng) = g.as_ref() {
                let voices = eng.voices();
                if voices.len() == 1 && voices[0] == "fallback" {
                    return SubsystemHealth::degraded(
                        SubsystemKind::KokoroTts,
                        "Kokoro engine in fallback mode (model weights missing)",
                    );
                }
                return SubsystemHealth::healthy(
                    SubsystemKind::KokoroTts,
                    format!(
                        "Kokoro ONNX loaded ({} voices, backend={:?})",
                        voices.len(),
                        eng.backend()
                    ),
                );
            }
        let (m, v) = self.configured_paths();
        match (m, v) {
            (Some(mp), Some(vp)) if mp.exists() && vp.exists() => SubsystemHealth::healthy(
                SubsystemKind::KokoroTts,
                format!("Kokoro ONNX ready (lazy load) at {}", mp.display()),
            ),
            (Some(mp), Some(vp)) => SubsystemHealth::unavailable(
                SubsystemKind::KokoroTts,
                format!(
                    "Configured Kokoro ONNX files missing: {}, {}",
                    mp.display(),
                    vp.display()
                ),
            ),
            _ => {
                if let Some((mp, _)) = Self::default_cache_files_present() {
                    SubsystemHealth::healthy(
                        SubsystemKind::KokoroTts,
                        format!("Kokoro cached ONNX found at {}", mp.display()),
                    )
                } else {
                    SubsystemHealth::unavailable(
                        SubsystemKind::KokoroTts,
                        "Kokoro ONNX model paths not configured or cached locally",
                    )
                }
            }
        }
    }

    async fn ensure_loaded(&self, allow_download: bool) -> Result<(), TtsError> {
        if self.engine.lock().ok().and_then(|g| g.clone()).is_some() {
            return Ok(());
        }
        let (m, v) = self.configured_paths();
        let eng = match (m, v) {
            (Some(mp), Some(vp)) => {
                if (!mp.exists() || !vp.exists()) && !allow_download {
                    return Err(TtsError::ModelUnavailable(format!(
                        "Kokoro files missing: {} / {}",
                        mp.display(),
                        vp.display()
                    )));
                }
                TtsEngine::with_paths(&mp.to_string_lossy(), &vp.to_string_lossy())
                    .await
                    .map_err(TtsError::ModelUnavailable)?
            }
            _ => {
                if !allow_download && Self::default_cache_files_present().is_none() {
                    return Err(TtsError::ModelUnavailable(
                        "Kokoro ONNX model not configured locally (run scripts/download_audio_models.sh or enable download)"
                            .into(),
                    ));
                }
                TtsEngine::new().await.map_err(TtsError::ModelUnavailable)?
            }
        };
        let voices = eng.voices();
        if voices.len() == 1 && voices[0] == "fallback" {
            return Err(TtsError::ModelUnavailable(
                "Kokoro loaded in fallback mode without real ONNX weights".into(),
            ));
        }
        if let Ok(mut g) = self.engine.lock() {
            *g = Some(Arc::new(eng));
        }
        Ok(())
    }

    async fn list_voices(&self) -> Vec<String> {
        if let Ok(g) = self.engine.lock()
            && let Some(eng) = g.as_ref() {
                let mut v = eng.voices();
                v.sort();
                return v;
            }
        DEFAULT_VOICE_PRESETS
            .iter()
            .map(|p| p.voice_id.to_string())
            .collect()
    }

    async fn synthesize(
        &self,
        text: &str,
        voice: &str,
        speed: f32,
        gain: f32,
    ) -> Result<SynthesizedAudio, TtsError> {
        self.cancel_flag.store(false, Ordering::SeqCst);
        if text.trim().is_empty() {
            return Err(TtsError::SynthesisFailed("cannot synthesize empty text".into()));
        }
        self.ensure_loaded(false).await?;
        if self.cancel_flag.load(Ordering::SeqCst) {
            return Err(TtsError::Cancelled);
        }
        let eng = self
            .engine
            .lock()
            .map_err(|_| TtsError::SynthesisFailed("lock poisoned".into()))?
            .clone()
            .ok_or_else(|| TtsError::ModelUnavailable("Kokoro engine not loaded".into()))?;

        let text_s = text.to_string();
        let voice_s = voice.to_string();
        let spd = speed.clamp(0.5, 2.0);
        let gn = gain.clamp(0.0, 2.0);

        let samples = tokio::task::spawn_blocking(move || {
            eng.synthesize_with_options(&text_s, Some(&voice_s), spd, gn, None)
        })
        .await
        .map_err(|e| TtsError::SynthesisFailed(e.to_string()))?
        .map_err(TtsError::SynthesisFailed)?;

        if self.cancel_flag.load(Ordering::SeqCst) {
            return Err(TtsError::Cancelled);
        }
        Ok(SynthesizedAudio {
            samples,
            sample_rate: KOKORO_SAMPLE_RATE,
            voice: voice.to_string(),
        })
    }

    fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }
}

/// Splits text into clean sentence chunks for streaming chunked Kokoro playback.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if matches!(ch, '.' | '!' | '?' | '\n') && current.trim().len() >= 12 {
            let trimmed = current.trim().to_string();
            if !trimmed.is_empty() {
                out.push(trimmed);
            }
            current.clear();
        }
    }
    let rem = current.trim().to_string();
    if !rem.is_empty() {
        out.push(rem);
    }
    out
}
