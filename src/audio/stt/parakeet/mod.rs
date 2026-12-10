use crate::audio::capture::{normalize_to_16k_mono, read_wav_f32};
use crate::core::state::{SubsystemHealth, SubsystemKind};
use async_trait::async_trait;
use parakeet_rs::{Parakeet, ParakeetTDT, TimestampMode, Transcriber};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SttError {
    #[error("Parakeet ONNX model directory is not configured or missing: {0}")]
    ModelUnavailable(String),
    #[error("Parakeet inference failed: {0}")]
    InferenceFailed(String),
    #[error("audio decoding failed: {0}")]
    AudioDecode(String),
    #[error("transcription cancelled")]
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub text: String,
    pub model_variant: String,
    pub duration_secs: f32,
}

enum LoadedParakeet {
    Ctc(Box<Parakeet>),
    Tdt(ParakeetTDT),
}

#[async_trait]
pub trait SttEngine: Send + Sync {
    async fn health_check(&self) -> SubsystemHealth;
    async fn configure_model_dir(&self, model_dir: Option<PathBuf>) -> Result<(), SttError>;
    async fn transcribe_pcm(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<TranscriptionOutput, SttError>;
    async fn transcribe_wav(&self, wav_path: &Path) -> Result<TranscriptionOutput, SttError>;
    fn cancel(&self);
}

pub struct ParakeetSttEngine {
    model_dir: Mutex<Option<PathBuf>>,
    loaded: Arc<Mutex<Option<(PathBuf, LoadedParakeet)>>>,
    cancel_flag: AtomicBool,
}

impl ParakeetSttEngine {
    pub fn new(model_dir: Option<PathBuf>) -> Self {
        Self {
            model_dir: Mutex::new(model_dir),
            loaded: Arc::new(Mutex::new(None)),
            cancel_flag: AtomicBool::new(false),
        }
    }

    fn detect_variant(dir: &Path) -> Option<&'static str> {
        if dir.join("encoder-model.onnx").exists()
            && dir.join("decoder_joint-model.onnx").exists()
            && dir.join("vocab.txt").exists()
        {
            Some("parakeet-tdt")
        } else if dir.join("model.onnx").exists() && dir.join("tokenizer.json").exists() {
            Some("parakeet-ctc")
        } else {
            None
        }
    }

    fn load_if_needed(
        loaded: &Arc<Mutex<Option<(PathBuf, LoadedParakeet)>>>,
        dir: &Path,
    ) -> Result<String, SttError> {
        let mut guard = loaded
            .lock()
            .map_err(|_| SttError::InferenceFailed("STT mutex poisoned".into()))?;
        if let Some((cached_dir, model)) = guard.as_ref()
            && cached_dir == dir {
                return Ok(match model {
                    LoadedParakeet::Ctc(_) => "parakeet-ctc".to_string(),
                    LoadedParakeet::Tdt(_) => "parakeet-tdt".to_string(),
                });
            }
        let variant = Self::detect_variant(dir).ok_or_else(|| {
            SttError::ModelUnavailable(format!(
                "{} does not contain Parakeet ONNX files (expected encoder-model.onnx + decoder_joint-model.onnx + vocab.txt, or model.onnx + tokenizer.json)",
                dir.display()
            ))
        })?;
        let model = if variant == "parakeet-tdt" {
            let tdt = ParakeetTDT::from_pretrained(dir, None)
                .map_err(|e| SttError::InferenceFailed(e.to_string()))?;
            LoadedParakeet::Tdt(tdt)
        } else {
            let ctc = Parakeet::from_pretrained(dir, None)
                .map_err(|e| SttError::InferenceFailed(e.to_string()))?;
            LoadedParakeet::Ctc(Box::new(ctc))
        };
        *guard = Some((dir.to_path_buf(), model));
        Ok(variant.to_string())
    }
}

#[async_trait]
impl SttEngine for ParakeetSttEngine {
    async fn health_check(&self) -> SubsystemHealth {
        let dir_opt = self.model_dir.lock().ok().and_then(|g| g.clone());
        let Some(dir) = dir_opt else {
            return SubsystemHealth::unavailable(
                SubsystemKind::ParakeetStt,
                "Parakeet ONNX model directory not configured",
            );
        };
        if !dir.exists() {
            return SubsystemHealth::unavailable(
                SubsystemKind::ParakeetStt,
                format!("Configured Parakeet model dir does not exist: {}", dir.display()),
            );
        }
        match Self::detect_variant(&dir) {
            Some(variant) => SubsystemHealth::healthy(
                SubsystemKind::ParakeetStt,
                format!("Parakeet ONNX ready ({variant}) at {}", dir.display()),
            ),
            None => SubsystemHealth::unavailable(
                SubsystemKind::ParakeetStt,
                format!(
                    "Parakeet ONNX model files missing in {} (only .nemo or incomplete files found)",
                    dir.display()
                ),
            ),
        }
    }

    async fn configure_model_dir(&self, model_dir: Option<PathBuf>) -> Result<(), SttError> {
        {
            let mut g = self
                .model_dir
                .lock()
                .map_err(|_| SttError::InferenceFailed("lock poisoned".into()))?;
            *g = model_dir.clone();
        }
        if let Some(dir) = model_dir {
            let loaded = Arc::clone(&self.loaded);
            tokio::task::spawn_blocking(move || Self::load_if_needed(&loaded, &dir))
                .await
                .map_err(|e| SttError::InferenceFailed(e.to_string()))??;
        }
        Ok(())
    }

    async fn transcribe_pcm(
        &self,
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<TranscriptionOutput, SttError> {
        self.cancel_flag.store(false, Ordering::SeqCst);
        let dir = self
            .model_dir
            .lock()
            .map_err(|_| SttError::InferenceFailed("lock poisoned".into()))?
            .clone()
            .ok_or_else(|| {
                SttError::ModelUnavailable("Parakeet ONNX model directory not configured".into())
            })?;

        let mono_16k = normalize_to_16k_mono(&samples, sample_rate, channels);
        if mono_16k.is_empty() {
            return Err(SttError::AudioDecode("empty audio buffer".into()));
        }
        let duration_secs = mono_16k.len() as f32 / 16_000.0;
        let loaded = Arc::clone(&self.loaded);

        if self.cancel_flag.load(Ordering::SeqCst) {
            return Err(SttError::Cancelled);
        }

        let (text, variant) = tokio::task::spawn_blocking(move || -> Result<(String, String), SttError> {
            let variant = Self::load_if_needed(&loaded, &dir)?;
            let mut guard = loaded
                .lock()
                .map_err(|_| SttError::InferenceFailed("lock poisoned".into()))?;
            let (_, model) = guard
                .as_mut()
                .ok_or_else(|| SttError::ModelUnavailable("model not loaded".into()))?;
            let res = match model {
                LoadedParakeet::Ctc(m) => {
                    m.transcribe_samples(mono_16k, 16_000, 1, Some(TimestampMode::Words))
                }
                LoadedParakeet::Tdt(m) => {
                    m.transcribe_samples(mono_16k, 16_000, 1, Some(TimestampMode::Words))
                }
            }
            .map_err(|e| SttError::InferenceFailed(e.to_string()))?;
            Ok((res.text.trim().to_string(), variant))
        })
        .await
        .map_err(|e| SttError::InferenceFailed(e.to_string()))??;

        if self.cancel_flag.load(Ordering::SeqCst) {
            return Err(SttError::Cancelled);
        }

        Ok(TranscriptionOutput {
            text,
            model_variant: variant,
            duration_secs,
        })
    }

    async fn transcribe_wav(&self, wav_path: &Path) -> Result<TranscriptionOutput, SttError> {
        let (samples, rate, ch) =
            read_wav_f32(wav_path).map_err(|e| SttError::AudioDecode(e.to_string()))?;
        self.transcribe_pcm(samples, rate, ch).await
    }

    fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::SeqCst);
    }
}
