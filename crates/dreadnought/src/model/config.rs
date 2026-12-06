use crate::safetensors::{parse_json, JsonValue};

/// Default target LLM repository on Hugging Face (Apache-2.0, 7.49 GiB BF16 across 3 shards; fits <16 GB VRAM).
pub const DEFAULT_MODEL_REPO: &str = "Qwen/Qwen3-4B-Instruct-2507";
/// Default EAGLE-3 draft model repository on Hugging Face (Apache-2.0, 416.7 MiB BF16; fits <1 GB VRAM).
pub const DEFAULT_DRAFT_MODEL_REPO: &str = "taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3";

/// Architectural configuration for a decoder-only Transformer.
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// `true` for Hugging Face NeoX split-half RoPE `(i, i + half)`; `false` for interleaved `(2*i, 2*i + 1)`.
    pub rope_neox: bool,
}

/// Architectural configuration plus tokenizer-control metadata parsed from Hugging Face `config.json`.
#[derive(Debug, Clone)]
pub struct HfModelMetadata {
    pub config: TransformerConfig,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub tie_word_embeddings: bool,
}

impl TransformerConfig {
    /// Small deterministic configuration for fast pure-Rust tests.
    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 128,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-5,
            rope_neox: false,
        }
    }

    /// Compact configuration sized for byte-level BPE (`vocab_size >= 256`).
    pub fn tiny_byte_bpe(vocab_size: usize) -> Self {
        Self {
            vocab_size: vocab_size.max(256),
            ..Self::tiny_test()
        }
    }

    /// Preset architectural configuration for `Qwen/Qwen3-4B-Instruct-2507`
    /// (`7.49 GiB` BF16 weights on Hugging Face, fitting comfortably under 16 GB VRAM).
    pub fn qwen3_4b_instruct_2507() -> Self {
        Self {
            vocab_size: 151_936,
            hidden_size: 2560,
            num_layers: 36,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 9728,
            max_seq_len: 262_144,
            rope_theta: 5_000_000.0,
            rms_norm_eps: 1e-6,
            rope_neox: true,
        }
    }

    /// Parses a Hugging Face `config.json` string into [`TransformerConfig`] (`rope_neox = true`).
    pub fn from_hf_config_json(json: &str) -> Result<Self, String> {
        Ok(Self::from_hf_config_json_with_meta(json)?.config)
    }

    /// Parses a Hugging Face `config.json` string into [`HfModelMetadata`].
    pub fn from_hf_config_json_with_meta(json: &str) -> Result<HfModelMetadata, String> {
        let root = parse_json(json)?;
        let required_usize = |key: &str| -> Result<usize, String> {
            root.get(key)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("HF config.json missing integer '{key}'"))
        };

        let vocab_size = required_usize("vocab_size")?;
        let hidden_size = required_usize("hidden_size")?;
        let num_layers = required_usize("num_hidden_layers")?;
        let num_heads = required_usize("num_attention_heads")?;
        let num_kv_heads = root
            .get("num_key_value_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(num_heads);
        let head_dim = match root.get("head_dim") {
            Some(v) if !matches!(v, JsonValue::Null) => v.as_usize().ok_or_else(|| {
                "HF config.json 'head_dim' must be a non-negative integer".to_string()
            })?,
            _ => {
                if num_heads == 0 || hidden_size % num_heads != 0 {
                    return Err(format!(
                        "HF config.json omits 'head_dim' and hidden_size ({hidden_size}) is not divisible by num_attention_heads ({num_heads})"
                    ));
                }
                hidden_size / num_heads
            }
        };
        let intermediate_size = required_usize("intermediate_size")?;
        let max_seq_len = root
            .get("max_position_embeddings")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4096);
        let rope_theta = root
            .get("rope_theta")
            .and_then(JsonValue::as_f64)
            .unwrap_or(10_000.0) as f32;
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-5) as f32;

        let parse_tok_id = |key: &str| -> Option<u32> {
            let v = root.get(key)?;
            if let Some(id) = v.as_u32() {
                return Some(id);
            }
            v.as_array()?.first()?.as_u32()
        };
        let bos_token_id = parse_tok_id("bos_token_id");
        let eos_token_id = parse_tok_id("eos_token_id");
        let tie_word_embeddings = root
            .get("tie_word_embeddings")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);

        let config = Self {
            vocab_size,
            hidden_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            rope_neox: true,
        };
        config.validate()?;
        Ok(HfModelMetadata {
            config,
            bos_token_id,
            eos_token_id,
            tie_word_embeddings,
        })
    }

    /// Returns a copy of this configuration with an updated `vocab_size`.
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        self.vocab_size = vocab_size;
        self
    }

    /// Validates architectural invariants for Transformer construction.
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("TransformerConfig.vocab_size must be > 0".to_string());
        }
        if self.hidden_size == 0 {
            return Err("TransformerConfig.hidden_size must be > 0".to_string());
        }
        if self.num_layers == 0 {
            return Err("TransformerConfig.num_layers must be > 0".to_string());
        }
        if self.num_heads == 0 {
            return Err("TransformerConfig.num_heads must be > 0".to_string());
        }
        if self.num_kv_heads == 0 {
            return Err("TransformerConfig.num_kv_heads must be > 0".to_string());
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err("TransformerConfig.head_dim must be a non-zero even integer".to_string());
        }
        if self.intermediate_size == 0 {
            return Err("TransformerConfig.intermediate_size must be > 0".to_string());
        }
        if self.max_seq_len == 0 {
            return Err("TransformerConfig.max_seq_len must be > 0".to_string());
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(format!(
                "TransformerConfig invariant violated: num_heads ({}) not divisible by num_kv_heads ({})",
                self.num_heads, self.num_kv_heads
            ));
        }
        let q_dim = self
            .num_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "TransformerConfig q_dim overflow".to_string())?;
        let kv_dim = self
            .num_kv_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "TransformerConfig kv_dim overflow".to_string())?;
        let _ = self
            .vocab_size
            .checked_mul(self.hidden_size)
            .ok_or_else(|| "TransformerConfig embed_tokens size overflow".to_string())?;
        let _ = q_dim
            .checked_mul(self.hidden_size)
            .ok_or_else(|| "TransformerConfig q_proj size overflow".to_string())?;
        let _ = kv_dim
            .checked_mul(self.hidden_size)
            .ok_or_else(|| "TransformerConfig kv_proj size overflow".to_string())?;
        let _ = self
            .intermediate_size
            .checked_mul(self.hidden_size)
            .ok_or_else(|| "TransformerConfig ffn size overflow".to_string())?;
        let _ = q_dim
            .checked_mul(self.head_dim)
            .ok_or_else(|| "TransformerConfig q_dim*head_dim overflow".to_string())?;
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!(
                "TransformerConfig.rope_theta must be finite and > 0, got {}",
                self.rope_theta
            ));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!(
                "TransformerConfig.rms_norm_eps must be finite and > 0, got {}",
                self.rms_norm_eps
            ));
        }
        Ok(())
    }
}
