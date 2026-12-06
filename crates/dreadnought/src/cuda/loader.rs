use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use cudarc::cublas::CudaBlas;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream};

use super::forward::CudaKvCache;
use super::kernels::CudaKernels;
use super::{cuda_device_info, CudaDeviceInfo};
use crate::model::{HfModelMetadata, TransformerConfig, TransformerModel};
use crate::safetensors::{
    deserialize_safetensors, f16_to_f32, f32_to_bf16, parse_json, DType, JsonValue, TensorView,
};

pub(super) struct CudaTransformerLayer {
    pub(super) attn_norm: CudaSlice<f32>,
    pub(super) wq: CudaSlice<half::bf16>,
    pub(super) wk: CudaSlice<half::bf16>,
    pub(super) wv: CudaSlice<half::bf16>,
    pub(super) wo: CudaSlice<half::bf16>,
    pub(super) q_norm: Option<CudaSlice<f32>>,
    pub(super) k_norm: Option<CudaSlice<f32>>,
    pub(super) ffn_norm: CudaSlice<f32>,
    pub(super) w_gate: CudaSlice<half::bf16>,
    pub(super) w_up: CudaSlice<half::bf16>,
    pub(super) w_down: CudaSlice<half::bf16>,
}

/// Native GPU Transformer model holding native BF16 projection weights and FP32 norms in VRAM.
pub struct CudaTransformerModel {
    pub(super) _ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) blas: CudaBlas,
    pub(super) kernels: CudaKernels,
    pub(super) device_info: CudaDeviceInfo,
    pub(super) config: TransformerConfig,
    pub(super) embed_tokens: Arc<CudaSlice<half::bf16>>,
    pub(super) layers: Vec<CudaTransformerLayer>,
    pub(super) final_norm: CudaSlice<f32>,
    pub(super) lm_head: Arc<CudaSlice<half::bf16>>,
}

#[derive(Default)]
struct PartialCudaLayer {
    attn_norm: Option<CudaSlice<f32>>,
    wq: Option<CudaSlice<half::bf16>>,
    wk: Option<CudaSlice<half::bf16>>,
    wv: Option<CudaSlice<half::bf16>>,
    wo: Option<CudaSlice<half::bf16>>,
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    ffn_norm: Option<CudaSlice<f32>>,
    w_gate: Option<CudaSlice<half::bf16>>,
    w_up: Option<CudaSlice<half::bf16>>,
    w_down: Option<CudaSlice<half::bf16>>,
}

struct ShardAccumulator {
    config: TransformerConfig,
    stream: Arc<CudaStream>,
    seen: BTreeSet<String>,
    embed_tokens: Option<Arc<CudaSlice<half::bf16>>>,
    layers: Vec<PartialCudaLayer>,
    final_norm: Option<CudaSlice<f32>>,
    lm_head: Option<Arc<CudaSlice<half::bf16>>>,
}

impl ShardAccumulator {
    fn new(config: TransformerConfig, stream: Arc<CudaStream>) -> Self {
        let mut layers = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            layers.push(PartialCudaLayer::default());
        }
        Self {
            config,
            stream,
            seen: BTreeSet::new(),
            embed_tokens: None,
            layers,
            final_norm: None,
            lm_head: None,
        }
    }

    fn ingest_shard(&mut self, bytes: &[u8], label: &str) -> Result<(), String> {
        let parsed: BTreeMap<String, TensorView<'_>> = deserialize_safetensors(bytes)?;
        let h = self.config.hidden_size;
        let q_dim = self.config.num_heads * self.config.head_dim;
        let kv_dim = self.config.num_kv_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let hd = self.config.head_dim;

        for (name, view) in parsed {
            if !self.seen.insert(name.clone()) {
                return Err(format!("duplicate tensor '{name}' in {label}"));
            }
            if name == "model.embed_tokens.weight" {
                check_shape(&name, &view.shape, &[self.config.vocab_size, h])?;
                self.embed_tokens = Some(Arc::new(upload_bf16(&self.stream, &view)?));
            } else if name == "model.norm.weight" {
                check_shape(&name, &view.shape, &[h])?;
                self.final_norm = Some(upload_f32(&self.stream, &view)?);
            } else if name == "lm_head.weight" {
                check_shape(&name, &view.shape, &[self.config.vocab_size, h])?;
                self.lm_head = Some(Arc::new(upload_bf16(&self.stream, &view)?));
            } else if let Some(rest) = name.strip_prefix("model.layers.") {
                let Some((idx_str, suffix)) = rest.split_once('.') else {
                    continue;
                };
                let Ok(layer_idx) = idx_str.parse::<usize>() else {
                    continue;
                };
                if layer_idx >= self.config.num_layers {
                    return Err(format!(
                        "tensor '{name}' layer index {layer_idx} >= {}",
                        self.config.num_layers
                    ));
                }
                let layer = &mut self.layers[layer_idx];
                match suffix {
                    "input_layernorm.weight" => {
                        check_shape(&name, &view.shape, &[h])?;
                        layer.attn_norm = Some(upload_f32(&self.stream, &view)?);
                    }
                    "self_attn.q_proj.weight" => {
                        check_shape(&name, &view.shape, &[q_dim, h])?;
                        layer.wq = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "self_attn.k_proj.weight" => {
                        check_shape(&name, &view.shape, &[kv_dim, h])?;
                        layer.wk = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "self_attn.v_proj.weight" => {
                        check_shape(&name, &view.shape, &[kv_dim, h])?;
                        layer.wv = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "self_attn.o_proj.weight" => {
                        check_shape(&name, &view.shape, &[h, q_dim])?;
                        layer.wo = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "self_attn.q_norm.weight" => {
                        check_shape(&name, &view.shape, &[hd])?;
                        layer.q_norm = Some(upload_f32(&self.stream, &view)?);
                    }
                    "self_attn.k_norm.weight" => {
                        check_shape(&name, &view.shape, &[hd])?;
                        layer.k_norm = Some(upload_f32(&self.stream, &view)?);
                    }
                    "post_attention_layernorm.weight" => {
                        check_shape(&name, &view.shape, &[h])?;
                        layer.ffn_norm = Some(upload_f32(&self.stream, &view)?);
                    }
                    "mlp.gate_proj.weight" => {
                        check_shape(&name, &view.shape, &[inter, h])?;
                        layer.w_gate = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "mlp.up_proj.weight" => {
                        check_shape(&name, &view.shape, &[inter, h])?;
                        layer.w_up = Some(upload_bf16(&self.stream, &view)?);
                    }
                    "mlp.down_proj.weight" => {
                        check_shape(&name, &view.shape, &[h, inter])?;
                        layer.w_down = Some(upload_bf16(&self.stream, &view)?);
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn finish(
        self,
        ctx: Arc<CudaContext>,
        blas: CudaBlas,
        kernels: CudaKernels,
        device_info: CudaDeviceInfo,
        allow_tied_lm_head: bool,
    ) -> Result<CudaTransformerModel, String> {
        let embed_tokens = self
            .embed_tokens
            .ok_or_else(|| "missing required tensor 'model.embed_tokens.weight'".to_string())?;
        let final_norm = self
            .final_norm
            .ok_or_else(|| "missing required tensor 'model.norm.weight'".to_string())?;
        let lm_head = match self.lm_head {
            Some(head) => head,
            None if allow_tied_lm_head => Arc::clone(&embed_tokens),
            None => {
                return Err(
                    "missing required tensor 'lm_head.weight' (tie_word_embeddings is false)"
                        .to_string(),
                )
            }
        };

        let mut layers = Vec::with_capacity(self.layers.len());
        for (i, p) in self.layers.into_iter().enumerate() {
            layers.push(CudaTransformerLayer {
                attn_norm: req_tensor(p.attn_norm, i, "input_layernorm.weight")?,
                wq: req_tensor(p.wq, i, "self_attn.q_proj.weight")?,
                wk: req_tensor(p.wk, i, "self_attn.k_proj.weight")?,
                wv: req_tensor(p.wv, i, "self_attn.v_proj.weight")?,
                wo: req_tensor(p.wo, i, "self_attn.o_proj.weight")?,
                q_norm: p.q_norm,
                k_norm: p.k_norm,
                ffn_norm: req_tensor(p.ffn_norm, i, "post_attention_layernorm.weight")?,
                w_gate: req_tensor(p.w_gate, i, "mlp.gate_proj.weight")?,
                w_up: req_tensor(p.w_up, i, "mlp.up_proj.weight")?,
                w_down: req_tensor(p.w_down, i, "mlp.down_proj.weight")?,
            });
        }

        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA stream sync failed after weight upload: {e}"))?;

        Ok(CudaTransformerModel {
            _ctx: ctx,
            stream: self.stream,
            blas,
            kernels,
            device_info,
            config: self.config,
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }
}

impl CudaTransformerModel {
    /// Streams a local HF directory directly into GPU BF16 VRAM without CPU FP32 expansion.
    pub fn from_hf_dir(dir: &Path, device_ordinal: usize) -> Result<(Self, HfModelMetadata), String> {
        let cfg_path = dir.join("config.json");
        let cfg_text = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {e}", cfg_path.display()))?;
        let meta = TransformerConfig::from_hf_config_json_with_meta(&cfg_text)?;

        let runtime = init_cuda_runtime(device_ordinal)?;
        let mut acc = ShardAccumulator::new(meta.config.clone(), Arc::clone(&runtime.stream));

        let index_path = dir.join("model.safetensors.index.json");
        let single_path = dir.join("model.safetensors");
        if index_path.exists() {
            let shard_names = parse_shard_filenames(&index_path)?;
            for fname in &shard_names {
                let path = dir.join(fname);
                let bytes = fs::read(&path)
                    .map_err(|e| format!("failed to read shard {}: {e}", path.display()))?;
                acc.ingest_shard(&bytes, fname)?;
            }
        } else if single_path.exists() {
            let bytes = fs::read(&single_path)
                .map_err(|e| format!("failed to read {}: {e}", single_path.display()))?;
            acc.ingest_shard(&bytes, "model.safetensors")?;
        } else {
            return Err(format!(
                "no model.safetensors or model.safetensors.index.json found in {}",
                dir.display()
            ));
        }

        let model = acc.finish(
            runtime.ctx,
            runtime.blas,
            runtime.kernels,
            runtime.device_info,
            meta.tie_word_embeddings,
        )?;
        Ok((model, meta))
    }

    /// Loads one or more in-memory safetensors shards directly onto GPU device `device_ordinal`.
    pub fn from_safetensors_shards(
        config: TransformerConfig,
        shards: &[&[u8]],
        allow_tied_lm_head: bool,
        device_ordinal: usize,
    ) -> Result<Self, String> {
        if shards.is_empty() {
            return Err("from_safetensors_shards requires at least one shard".to_string());
        }
        config.validate()?;
        let runtime = init_cuda_runtime(device_ordinal)?;
        let mut acc = ShardAccumulator::new(config, runtime.stream);
        for (idx, shard) in shards.iter().enumerate() {
            acc.ingest_shard(shard, &format!("shard {idx}"))?;
        }
        acc.finish(
            runtime.ctx,
            runtime.blas,
            runtime.kernels,
            runtime.device_info,
            allow_tied_lm_head,
        )
    }

    /// Uploads a CPU `TransformerModel` (for example deterministic test models) to GPU.
    pub fn from_cpu_model(model: &TransformerModel, device_ordinal: usize) -> Result<Self, String> {
        let bytes = model.to_safetensors_bytes();
        Self::from_safetensors_shards(model.config().clone(), &[&bytes], true, device_ordinal)
    }

    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.device_info
    }

    /// Allocates a resident GPU KV cache and scratch workspace for `max_ctx` sequence positions.
    pub fn new_kv_cache(&self, max_ctx: usize) -> Result<CudaKvCache, String> {
        CudaKvCache::new(&self.stream, &self.config, max_ctx)
    }
}

struct CudaRuntimeHandles {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    kernels: CudaKernels,
    device_info: CudaDeviceInfo,
}

fn init_cuda_runtime(device_ordinal: usize) -> Result<CudaRuntimeHandles, String> {
    let device_info = cuda_device_info(device_ordinal)?;
    let ctx = CudaContext::new(device_ordinal)
        .map_err(|e| format!("CUDA context creation failed on device {device_ordinal}: {e}"))?;
    let stream = ctx.default_stream();
    let blas = CudaBlas::new(Arc::clone(&stream))
        .map_err(|e| format!("cuBLAS initialization failed: {e}"))?;
    let kernels = CudaKernels::compile(&ctx)?;
    Ok(CudaRuntimeHandles {
        ctx,
        stream,
        blas,
        kernels,
        device_info,
    })
}

fn parse_shard_filenames(index_path: &Path) -> Result<BTreeSet<String>, String> {
    let idx_text = fs::read_to_string(index_path)
        .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
    let idx_json = parse_json(&idx_text)?;
    let weight_map = idx_json
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| format!("{} missing 'weight_map' object", index_path.display()))?;

    let mut shard_names = BTreeSet::new();
    for (_, val) in weight_map {
        let fname = val
            .as_str()
            .ok_or_else(|| format!("non-string shard filename in {}", index_path.display()))?;
        if fname.is_empty() || fname.contains('/') || fname.contains('\\') || fname.contains("..") {
            return Err(format!(
                "unsafe shard filename '{fname}' in {}",
                index_path.display()
            ));
        }
        shard_names.insert(fname.to_string());
    }
    if shard_names.is_empty() {
        return Err(format!("empty 'weight_map' in {}", index_path.display()));
    }
    Ok(shard_names)
}

fn check_shape(name: &str, actual: &[usize], expected: &[usize]) -> Result<(), String> {
    if actual != expected {
        Err(format!(
            "tensor '{name}' shape mismatch: expected {expected:?}, got {actual:?}"
        ))
    } else {
        Ok(())
    }
}

fn req_tensor<T>(opt: Option<T>, layer_idx: usize, suffix: &str) -> Result<T, String> {
    opt.ok_or_else(|| format!("missing required tensor 'model.layers.{layer_idx}.{suffix}'"))
}

fn upload_f32(stream: &Arc<CudaStream>, view: &TensorView<'_>) -> Result<CudaSlice<f32>, String> {
    let vals = view.to_f32_vec()?;
    stream
        .clone_htod(&vals)
        .map_err(|e| format!("CUDA clone_htod(f32) failed: {e}"))
}

fn upload_bf16(
    stream: &Arc<CudaStream>,
    view: &TensorView<'_>,
) -> Result<CudaSlice<half::bf16>, String> {
    let count = view.numel()?;
    let expected_bytes = count
        .checked_mul(view.dtype.byte_size())
        .ok_or_else(|| "tensor byte length overflow".to_string())?;
    if view.data.len() != expected_bytes {
        return Err(format!(
            "tensor byte length mismatch: expected {expected_bytes}, got {}",
            view.data.len()
        ));
    }

    let mut host = Vec::with_capacity(count);
    match view.dtype {
        DType::BF16 => {
            for chunk in view.data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                host.push(half::bf16::from_bits(bits));
            }
        }
        DType::F32 => {
            for chunk in view.data.chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                host.push(half::bf16::from_bits(f32_to_bf16(val)));
            }
        }
        DType::F16 => {
            for chunk in view.data.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                host.push(half::bf16::from_bits(f32_to_bf16(f16_to_f32(bits))));
            }
        }
        other => {
            return Err(format!("cannot upload {} tensor as bf16", other.as_str()));
        }
    }

    stream
        .clone_htod(&host)
        .map_err(|e| format!("CUDA clone_htod(bf16) failed: {e}"))
}
