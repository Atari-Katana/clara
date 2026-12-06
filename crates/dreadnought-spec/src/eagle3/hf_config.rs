use super::st_json::{parse_json, JsonValue};

/// Architectural configuration for a full Hugging Face 1-layer Transformer EAGLE-3 draft model
/// (such as `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`).
#[derive(Debug, Clone)]
pub struct Eagle3HfConfig {
    pub vocab_size: usize,
    pub draft_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub num_fusion_layers: usize,
}

impl Eagle3HfConfig {
    /// Validates architectural invariants of an [`Eagle3HfConfig`].
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0
            || self.draft_vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
            || !self.num_heads.is_multiple_of(self.num_kv_heads)
            || self.num_fusion_layers == 0
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps < 0.0
        {
            return Err("invalid EAGLE-3 config architectural dimensions".to_string());
        }
        Ok(())
    }

    /// Parses a Hugging Face EAGLE-3 `config.json` payload.
    pub fn from_hf_config_json(json: &str) -> Result<Self, String> {
        let root = parse_json(json)?;
        let req = |key: &str| -> Result<usize, String> {
            root.get(key)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("EAGLE-3 config.json missing integer '{key}'"))
        };

        let vocab_size = req("vocab_size")?;
        let draft_vocab_size = root
            .get("draft_vocab_size")
            .and_then(JsonValue::as_usize)
            .unwrap_or(vocab_size);
        let hidden_size = req("hidden_size")?;
        let intermediate_size = req("intermediate_size")?;
        let num_heads = req("num_attention_heads")?;
        let num_kv_heads = root
            .get("num_key_value_heads")
            .and_then(JsonValue::as_usize)
            .unwrap_or(num_heads);
        let head_dim = match root.get("head_dim") {
            Some(v) => v.as_usize().ok_or_else(|| {
                "EAGLE-3 config.json invalid non-integer 'head_dim'".to_string()
            })?,
            None => {
                if num_heads == 0 || hidden_size % num_heads != 0 {
                    return Err(
                        "EAGLE-3 config.json 'hidden_size' must be divisible by 'num_attention_heads' when 'head_dim' is omitted"
                            .to_string(),
                    );
                }
                hidden_size / num_heads
            }
        };
        let rope_theta = root
            .get("rope_theta")
            .and_then(JsonValue::as_f64)
            .unwrap_or(10_000.0) as f32;
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .unwrap_or(1e-5) as f32;
        let num_fusion_layers = root
            .get("num_fusion_layers")
            .and_then(JsonValue::as_usize)
            .unwrap_or(3)
            .max(1);

        let cfg = Self {
            vocab_size,
            draft_vocab_size,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_norm_eps,
            num_fusion_layers,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}
