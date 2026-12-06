use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::serving::{DreadnoughtServingEngine, RotorQuantPageCodec};
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::{
    DraftProposal, Eagle3Config, Eagle3DraftHead, Eagle3DraftModel, Eagle3HfDraftModel,
};

use crate::memory::ContextMessage;

use super::{dreadnought_kv_max_pages, wire_role, AdapterError};

pub(super) enum ActiveDraft {
    Head(Eagle3DraftHead),
    Hf(Box<Eagle3HfDraftModel>),
}

impl Eagle3DraftModel for ActiveDraft {
    fn propose(
        &mut self,
        last_token: u32,
        fused_hidden: &[Vec<f32>],
        draft_steps: usize,
        temperature: f32,
    ) -> DraftProposal {
        match self {
            ActiveDraft::Head(d) => d.propose(last_token, fused_hidden, draft_steps, temperature),
            ActiveDraft::Hf(d) => d.propose(last_token, fused_hidden, draft_steps, temperature),
        }
    }
}

pub(super) enum ActiveEngine {
    Cpu {
        serving: Box<Mutex<DreadnoughtServingEngine<RotorQuantPageCodec>>>,
        draft: Box<Mutex<ActiveDraft>>,
        spec_cfg: Eagle3Config,
    },
    #[cfg(feature = "cuda")]
    Cuda(Box<Mutex<super::dreadnought_cuda::CudaBackendState>>),
}

/// Concrete Dreadnought serving backend (`dreadnought::tokenizer::BpeTokenizer` +
/// `dreadnought-core` RadixCache + `dreadnought-rotorquant` KV compression + `dreadnought-spec` EAGLE-3,
/// or native CUDA + cuBLAS BF16 execution when built with `--features cuda`).
pub struct DreadnoughtInferenceBackend {
    pub(super) config: TransformerConfig,
    pub(super) tokenizer: BpeTokenizer,
    pub(super) rotor_mode: RotorQuantMode,
    pub(super) engine: ActiveEngine,
    pub(super) eos_token_id: Option<u32>,
    pub(super) use_chatml: bool,
}

impl DreadnoughtInferenceBackend {
    pub fn new(rotor_mode: RotorQuantMode, model_seed: u64, rotor_seed: u64) -> Self {
        let tokenizer = BpeTokenizer::default_byte_bpe();
        let cfg = TransformerConfig::tiny_byte_bpe(tokenizer.vocab_size());
        let model = TransformerModel::new_deterministic(cfg.clone(), model_seed);
        let max_pages = dreadnought_kv_max_pages(cfg.max_seq_len);
        let serving = DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            max_pages,
            4,
            rotor_mode,
            rotor_seed,
            0,
        );
        let draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);
        let spec_cfg = Eagle3Config {
            draft_steps: 3,
            fusion_layers: vec![0, 1, 3],
            temperature: 0.0,
            seed: 7,
        };
        Self {
            config: cfg,
            tokenizer,
            rotor_mode,
            engine: ActiveEngine::Cpu {
                serving: Box::new(Mutex::new(serving)),
                draft: Box::new(Mutex::new(ActiveDraft::Head(draft))),
                spec_cfg,
            },
            eos_token_id: None,
            use_chatml: false,
        }
    }

    pub fn tokenizer(&self) -> &BpeTokenizer {
        &self.tokenizer
    }

    /// Returns a human-readable execution target label (GPU name + CUDA BF16 vs CPU FP32).
    pub fn execution_device_label(&self) -> String {
        match &self.engine {
            ActiveEngine::Cpu { .. } => "CPU (FP32)".to_string(),
            #[cfg(feature = "cuda")]
            ActiveEngine::Cuda(state) => state
                .lock()
                .map(|g| g.device_label())
                .unwrap_or_else(|_| "CUDA BF16".to_string()),
        }
    }

    /// Constructs a [`DreadnoughtInferenceBackend`] from real F32/F16/BF16 Safetensors checkpoint bytes.
    pub fn from_safetensors(
        config: TransformerConfig,
        model_safetensors: &[u8],
        draft_safetensors: Option<&[u8]>,
        tokenizer: BpeTokenizer,
        rotor_mode: RotorQuantMode,
        rotor_seed: u64,
    ) -> Result<Self, AdapterError> {
        let model = TransformerModel::from_safetensors_bytes(config.clone(), model_safetensors)
            .map_err(|e| AdapterError::BackendFailure(format!("model safetensors load: {e}")))?;
        let fusion_layers = vec![
            0,
            config.num_layers / 2,
            config.num_layers.saturating_sub(1),
        ];
        let draft = match draft_safetensors {
            Some(bytes) => Eagle3DraftHead::from_safetensors_bytes(
                config.vocab_size,
                config.hidden_size,
                fusion_layers.len(),
                bytes,
                999,
            )
            .map_err(|e| AdapterError::BackendFailure(format!("draft safetensors load: {e}")))?,
            None => Eagle3DraftHead::new_deterministic(
                config.vocab_size,
                config.hidden_size,
                fusion_layers.len(),
                999,
            ),
        };
        let max_pages = dreadnought_kv_max_pages(config.max_seq_len);
        let serving = DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            max_pages,
            4,
            rotor_mode,
            rotor_seed,
            0,
        );
        let spec_cfg = Eagle3Config {
            draft_steps: 3,
            fusion_layers,
            temperature: 0.0,
            seed: 7,
        };
        let use_chatml = tokenizer.supports_chatml();
        let eos_token_id = tokenizer.token_id("<|im_end|>");
        Ok(Self {
            config,
            tokenizer,
            rotor_mode,
            engine: ActiveEngine::Cpu {
                serving: Box::new(Mutex::new(serving)),
                draft: Box::new(Mutex::new(ActiveDraft::Head(draft))),
                spec_cfg,
            },
            eos_token_id,
            use_chatml,
        })
    }

    /// Loads a local Hugging Face target LLM directory (`config.json`, `tokenizer.json`,
    /// single or sharded `.safetensors`) and an optional EAGLE-3 draft directory into Dreadnought.
    pub fn from_hf_dirs(
        model_dir: &Path,
        draft_dir: Option<&Path>,
        rotor_mode: RotorQuantMode,
        rotor_seed: u64,
    ) -> Result<Self, AdapterError> {
        let tokenizer = BpeTokenizer::from_hf_tokenizer_file(&model_dir.join("tokenizer.json"))
            .map_err(|e| AdapterError::BackendFailure(format!("HF tokenizer load: {e}")))?;

        #[cfg(feature = "cuda")]
        {
            match super::dreadnought_cuda::CudaBackendState::from_hf_dir(model_dir, &tokenizer, 0) {
                Ok((cuda_state, meta)) => {
                    let use_chatml = tokenizer.supports_chatml();
                    let eos_token_id = meta
                        .eos_token_id
                        .or_else(|| tokenizer.token_id("<|im_end|>"));
                    return Ok(Self {
                        config: meta.config,
                        tokenizer,
                        rotor_mode,
                        engine: ActiveEngine::Cuda(Box::new(Mutex::new(cuda_state))),
                        eos_token_id,
                        use_chatml,
                    });
                }
                Err(err) => {
                    eprintln!(
                        "Warning: CUDA GPU init/load unavailable ({err}); falling back to CPU execution"
                    );
                }
            }
        }

        let t_load = Instant::now();
        eprintln!("Loading Dreadnought HF model from {}...", model_dir.display());
        let (model, meta) = TransformerModel::from_hf_dir(model_dir)
            .map_err(|e| AdapterError::BackendFailure(format!("HF model dir load: {e}")))?;

        let cfg = meta.config;
        let num_layers = cfg.num_layers;
        let mut fusion_layers = if num_layers == 36 {
            vec![2, 17, 33]
        } else if num_layers >= 4 {
            vec![
                (num_layers / 12).min(num_layers - 1),
                num_layers / 2,
                num_layers.saturating_sub(3).max(num_layers / 2),
            ]
        } else {
            vec![
                0,
                num_layers / 2,
                num_layers.saturating_sub(1),
            ]
        };
        if fusion_layers.len() > 3 {
            fusion_layers.truncate(3);
        }

        let draft = match draft_dir {
            Some(ddir) if ddir.join("config.json").exists() => {
                eprintln!("Loading EAGLE-3 draft model from {}...", ddir.display());
                ActiveDraft::Hf(Box::new(
                    Eagle3HfDraftModel::from_hf_dir(ddir, model.embed_tokens_arc(), 999)
                        .map_err(|e| {
                            AdapterError::BackendFailure(format!("HF EAGLE-3 draft load: {e}"))
                        })?,
                ))
            }
            Some(ddir) => {
                let bytes = std::fs::read(ddir.join("model.safetensors")).map_err(|e| {
                    AdapterError::BackendFailure(format!("draft safetensors read: {e}"))
                })?;
                let head = Eagle3DraftHead::from_safetensors_bytes(
                    cfg.vocab_size,
                    cfg.hidden_size,
                    fusion_layers.len(),
                    &bytes,
                    999,
                )
                .map_err(|e| AdapterError::BackendFailure(format!("draft head load: {e}")))?;
                ActiveDraft::Head(head)
            }
            None => ActiveDraft::Head(Eagle3DraftHead::new_deterministic(
                cfg.vocab_size,
                cfg.hidden_size,
                fusion_layers.len(),
                999,
            )),
        };

        eprintln!(
            "Loaded Dreadnought model + tokenizer + EAGLE-3 draft in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );

        let max_pages = dreadnought_kv_max_pages(cfg.max_seq_len);
        let serving = DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            max_pages,
            4,
            rotor_mode,
            rotor_seed,
            0,
        );
        let spec_cfg = Eagle3Config {
            draft_steps: 4,
            fusion_layers,
            temperature: 0.0,
            seed: 2026,
        };
        let use_chatml = tokenizer.supports_chatml();
        let eos_token_id = meta
            .eos_token_id
            .or_else(|| tokenizer.token_id("<|im_end|>"));

        Ok(Self {
            config: cfg,
            tokenizer,
            rotor_mode,
            engine: ActiveEngine::Cpu {
                serving: Box::new(Mutex::new(serving)),
                draft: Box::new(Mutex::new(draft)),
                spec_cfg,
            },
            eos_token_id,
            use_chatml,
        })
    }

    pub(super) fn encode_prompt_tokens(&self, messages: &[ContextMessage]) -> Vec<u32> {
        let prompt = if self.use_chatml {
            let pairs: Vec<(&str, &str)> = messages
                .iter()
                .map(|m| (wire_role(m.role.as_str()), m.content.as_str()))
                .collect();
            self.tokenizer.format_chatml(&pairs)
        } else {
            let mut p = String::new();
            for m in messages {
                if !p.is_empty() {
                    p.push('\n');
                }
                p.push_str(wire_role(&m.role));
                p.push_str(": ");
                p.push_str(&m.content);
            }
            p
        };

        let mut tokens = self.tokenizer.encode(&prompt);
        if tokens.is_empty() {
            tokens.push(1);
        }
        let max_prompt = self.config.max_seq_len.min(4096).saturating_sub(16).max(1);
        if tokens.len() > max_prompt {
            // Preserve leading system/persona message tokens while keeping the newest user suffix.
            if let Some(first_sys) = messages.first().filter(|m| wire_role(&m.role) == "system") {
                let sys_formatted = if self.use_chatml && self.tokenizer.supports_chatml() {
                    self.tokenizer
                        .format_chatml(&[("system", first_sys.content.as_str())])
                } else {
                    format!("system: {}\n", first_sys.content)
                };
                let sys_tokens = self.tokenizer.encode(&sys_formatted);
                if sys_tokens.len() < max_prompt {
                    let sys_keep = sys_tokens.len().min(max_prompt / 2);
                    let tail_keep = max_prompt - sys_keep;
                    let mut combined = Vec::with_capacity(max_prompt);
                    combined.extend_from_slice(&sys_tokens[..sys_keep]);
                    let tail_start = tokens.len().saturating_sub(tail_keep);
                    combined.extend_from_slice(&tokens[tail_start..]);
                    return combined;
                }
            }
            let start = tokens.len() - max_prompt;
            tokens = tokens[start..].to_vec();
        }
        tokens
    }
}
