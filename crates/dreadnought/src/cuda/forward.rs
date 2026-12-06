use std::sync::Arc;

use cudarc::cublas::{sys::cublasOperation_t, Gemm, GemmConfig};
use cudarc::driver::{CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::loader::CudaTransformerModel;
use crate::model::TransformerConfig;
use crate::sampler::{Sampler, SamplingParams};

struct CudaWorkspace {
    x: CudaSlice<f32>,
    norm_bf16: CudaSlice<half::bf16>,
    q: CudaSlice<half::bf16>,
    k: CudaSlice<half::bf16>,
    v: CudaSlice<half::bf16>,
    attn_out: CudaSlice<half::bf16>,
    proj_bf16: CudaSlice<half::bf16>,
    gate: CudaSlice<half::bf16>,
    up: CudaSlice<half::bf16>,
    logits_bf16: CudaSlice<half::bf16>,
}

/// Resident GPU BF16 KV cache plus pre-allocated single-token activation workspace.
pub struct CudaKvCache {
    k_layers: Vec<CudaSlice<half::bf16>>,
    v_layers: Vec<CudaSlice<half::bf16>>,
    ws: CudaWorkspace,
    max_ctx: usize,
    kv_dim: usize,
    seq_len: usize,
}

impl CudaKvCache {
    pub(super) fn new(
        stream: &Arc<CudaStream>,
        cfg: &TransformerConfig,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let max_ctx = max_ctx.clamp(1, cfg.max_seq_len);
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let layer_elems = max_ctx
            .checked_mul(kv_dim)
            .ok_or_else(|| "CudaKvCache layer size overflow".to_string())?;

        let mut k_layers = Vec::with_capacity(cfg.num_layers);
        let mut v_layers = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_layers.push(
                stream
                    .alloc_zeros::<half::bf16>(layer_elems)
                    .map_err(|e| format!("VRAM KV allocation failed (K): {e}"))?,
            );
            v_layers.push(
                stream
                    .alloc_zeros::<half::bf16>(layer_elems)
                    .map_err(|e| format!("VRAM KV allocation failed (V): {e}"))?,
            );
        }

        let alloc_bf16 = |n: usize, label: &str| -> Result<CudaSlice<half::bf16>, String> {
            stream
                .alloc_zeros::<half::bf16>(n)
                .map_err(|e| format!("VRAM scratch allocation failed ({label}): {e}"))
        };
        let ws = CudaWorkspace {
            x: stream
                .alloc_zeros::<f32>(h)
                .map_err(|e| format!("VRAM scratch allocation failed (x): {e}"))?,
            norm_bf16: alloc_bf16(h, "norm_bf16")?,
            q: alloc_bf16(q_dim, "q")?,
            k: alloc_bf16(kv_dim, "k")?,
            v: alloc_bf16(kv_dim, "v")?,
            attn_out: alloc_bf16(q_dim, "attn_out")?,
            proj_bf16: alloc_bf16(h, "proj_bf16")?,
            gate: alloc_bf16(inter, "gate")?,
            up: alloc_bf16(inter, "up")?,
            logits_bf16: alloc_bf16(cfg.vocab_size, "logits_bf16")?,
        };

        Ok(Self {
            k_layers,
            v_layers,
            ws,
            max_ctx,
            kv_dim,
            seq_len: 0,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.seq_len = self.seq_len.min(new_len);
    }
}

/// Generation controls for `CudaTransformerModel::generate_streaming`.
#[derive(Debug, Clone)]
pub struct CudaGenerationConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_token_ids: Vec<u32>,
}

/// Result of a GPU generation pass.
#[derive(Debug, Clone)]
pub struct CudaGenerationOutput {
    pub prompt_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub final_logits: Vec<f32>,
    pub ttft_ms: f64,
    pub total_ms: f64,
}

impl CudaTransformerModel {
    fn bf16_matvec_row_major(
        &self,
        w: &CudaSlice<half::bf16>,
        x: &CudaSlice<half::bf16>,
        out: &mut CudaSlice<half::bf16>,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<(), String> {
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: out_dim as i32,
            n: 1,
            k: in_dim as i32,
            alpha: half::bf16::ONE,
            lda: in_dim as i32,
            ldb: in_dim as i32,
            beta: half::bf16::ZERO,
            ldc: out_dim as i32,
        };
        unsafe { self.blas.gemm(cfg, w, x, out) }
            .map_err(|e| format!("cuBLAS BF16 GEMM failed ({out_dim}x{in_dim}): {e}"))
    }

    fn launch_rms_norm(
        &self,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let n_i32 = n as i32;
        let eps = self.config.rms_norm_eps;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.rms_norm_f32_to_bf16)
                .arg(x)
                .arg(weight)
                .arg(out)
                .arg(&n_i32)
                .arg(&eps)
                .launch(cfg)
        }
        .map_err(|e| format!("rms_norm kernel launch failed: {e}"))?;
        Ok(())
    }

    fn launch_qk_norm_rope(
        &self,
        buf: &mut CudaSlice<half::bf16>,
        norm_w: &CudaSlice<f32>,
        has_norm: bool,
        num_heads: usize,
        pos: usize,
    ) -> Result<(), String> {
        let head_dim = self.config.head_dim;
        let has_norm_i32 = if has_norm { 1i32 } else { 0i32 };
        let num_heads_i32 = num_heads as i32;
        let head_dim_i32 = head_dim as i32;
        let pos_i32 = pos as i32;
        let theta = self.config.rope_theta;
        let eps = self.config.rms_norm_eps;
        let rope_neox_i32 = if self.config.rope_neox { 1i32 } else { 0i32 };
        let cfg = LaunchConfig {
            grid_dim: (num_heads as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: ((128 + head_dim) * std::mem::size_of::<f32>()) as u32,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.qk_norm_and_rope_bf16)
                .arg(buf)
                .arg(norm_w)
                .arg(&has_norm_i32)
                .arg(&num_heads_i32)
                .arg(&head_dim_i32)
                .arg(&pos_i32)
                .arg(&theta)
                .arg(&eps)
                .arg(&rope_neox_i32)
                .launch(cfg)
        }
        .map_err(|e| format!("qk_norm_and_rope kernel launch failed: {e}"))?;
        Ok(())
    }

    fn launch_residual_add(
        &self,
        x: &mut CudaSlice<f32>,
        delta: &CudaSlice<half::bf16>,
        n: usize,
    ) -> Result<(), String> {
        let n_i32 = n as i32;
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.residual_add_bf16_to_f32)
                .arg(x)
                .arg(delta)
                .arg(&n_i32)
                .launch(cfg)
        }
        .map_err(|e| format!("residual_add kernel launch failed: {e}"))?;
        Ok(())
    }

    fn forward_layers(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut CudaKvCache,
    ) -> Result<(), String> {
        let cfg = &self.config;
        if (token_id as usize) >= cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab_size {}", cfg.vocab_size));
        }
        if pos >= kv.max_ctx {
            return Err(format!("pos {pos} >= CudaKvCache max_ctx {}", kv.max_ctx));
        }

        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let h_i32 = h as i32;
        let kv_dim_i32 = kv_dim as i32;
        let pos_i32 = pos as i32;
        let seq_len_i32 = (pos + 1) as i32;
        let num_heads_i32 = cfg.num_heads as i32;
        let num_kv_heads_i32 = cfg.num_kv_heads as i32;
        let head_dim_i32 = cfg.head_dim as i32;
        let inter_i32 = inter as i32;

        let embed_cfg = LaunchConfig {
            grid_dim: ((h as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.kernels.embed_bf16_to_f32)
                .arg(self.embed_tokens.as_ref())
                .arg(&token_id)
                .arg(&mut kv.ws.x)
                .arg(&h_i32)
                .launch(embed_cfg)
        }
        .map_err(|e| format!("embed kernel launch failed: {e}"))?;

        let kv_write_cfg = LaunchConfig {
            grid_dim: ((kv_dim as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let attn_cfg = LaunchConfig {
            grid_dim: (cfg.num_heads as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: ((2 * cfg.head_dim + 128) * std::mem::size_of::<f32>()) as u32,
        };
        let swiglu_cfg = LaunchConfig {
            grid_dim: ((inter as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.launch_rms_norm(&kv.ws.x, &layer.attn_norm, &mut kv.ws.norm_bf16, h)?;

            self.bf16_matvec_row_major(&layer.wq, &kv.ws.norm_bf16, &mut kv.ws.q, q_dim, h)?;
            self.bf16_matvec_row_major(&layer.wk, &kv.ws.norm_bf16, &mut kv.ws.k, kv_dim, h)?;
            self.bf16_matvec_row_major(&layer.wv, &kv.ws.norm_bf16, &mut kv.ws.v, kv_dim, h)?;

            self.launch_qk_norm_rope(
                &mut kv.ws.q,
                layer.q_norm.as_ref().unwrap_or(&layer.attn_norm),
                layer.q_norm.is_some(),
                cfg.num_heads,
                pos,
            )?;
            self.launch_qk_norm_rope(
                &mut kv.ws.k,
                layer.k_norm.as_ref().unwrap_or(&layer.attn_norm),
                layer.k_norm.is_some(),
                cfg.num_kv_heads,
                pos,
            )?;

            let k_cache = &mut kv.k_layers[layer_idx];
            let v_cache = &mut kv.v_layers[layer_idx];
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.kv_cache_write_bf16)
                    .arg(&kv.ws.k)
                    .arg(&kv.ws.v)
                    .arg(k_cache)
                    .arg(v_cache)
                    .arg(&kv_dim_i32)
                    .arg(&pos_i32)
                    .launch(kv_write_cfg)
            }
            .map_err(|e| format!("kv_cache_write kernel launch failed: {e}"))?;

            unsafe {
                self.stream
                    .launch_builder(&self.kernels.gqa_attention_decode_bf16)
                    .arg(&kv.ws.q)
                    .arg(&kv.k_layers[layer_idx])
                    .arg(&kv.v_layers[layer_idx])
                    .arg(&mut kv.ws.attn_out)
                    .arg(&num_heads_i32)
                    .arg(&num_kv_heads_i32)
                    .arg(&head_dim_i32)
                    .arg(&seq_len_i32)
                    .arg(&scale)
                    .launch(attn_cfg)
            }
            .map_err(|e| format!("gqa_attention_decode kernel launch failed: {e}"))?;

            self.bf16_matvec_row_major(&layer.wo, &kv.ws.attn_out, &mut kv.ws.proj_bf16, h, q_dim)?;
            self.launch_residual_add(&mut kv.ws.x, &kv.ws.proj_bf16, h)?;

            self.launch_rms_norm(&kv.ws.x, &layer.ffn_norm, &mut kv.ws.norm_bf16, h)?;
            self.bf16_matvec_row_major(&layer.w_gate, &kv.ws.norm_bf16, &mut kv.ws.gate, inter, h)?;
            self.bf16_matvec_row_major(&layer.w_up, &kv.ws.norm_bf16, &mut kv.ws.up, inter, h)?;

            unsafe {
                self.stream
                    .launch_builder(&self.kernels.swiglu_bf16)
                    .arg(&mut kv.ws.gate)
                    .arg(&kv.ws.up)
                    .arg(&inter_i32)
                    .launch(swiglu_cfg)
            }
            .map_err(|e| format!("swiglu kernel launch failed: {e}"))?;

            self.bf16_matvec_row_major(&layer.w_down, &kv.ws.gate, &mut kv.ws.proj_bf16, h, inter)?;
            self.launch_residual_add(&mut kv.ws.x, &kv.ws.proj_bf16, h)?;
        }

        kv.seq_len = pos + 1;
        Ok(())
    }

    /// Runs transformer layers for a prefill token without computing or downloading vocab logits.
    pub fn forward_token_prefill(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut CudaKvCache,
    ) -> Result<(), String> {
        self.forward_layers(token_id, pos, kv)
    }

    /// Runs a full single-token causal pass on GPU and returns FP32 vocabulary logits.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut CudaKvCache,
    ) -> Result<Vec<f32>, String> {
        self.forward_layers(token_id, pos, kv)?;
        let h = self.config.hidden_size;
        self.launch_rms_norm(&kv.ws.x, &self.final_norm, &mut kv.ws.norm_bf16, h)?;
        self.bf16_matvec_row_major(
            self.lm_head.as_ref(),
            &kv.ws.norm_bf16,
            &mut kv.ws.logits_bf16,
            self.config.vocab_size,
            h,
        )?;
        let bf16_logits = self
            .stream
            .clone_dtoh(&kv.ws.logits_bf16)
            .map_err(|e| format!("CUDA clone_dtoh(logits) failed: {e}"))?;
        self.stream
            .synchronize()
            .map_err(|e| format!("CUDA stream synchronize failed: {e}"))?;
        Ok(bf16_logits.into_iter().map(half::bf16::to_f32).collect())
    }

    /// Runs GPU prefill + autoregressive decode, streaming tokens as they are sampled.
    pub fn generate_streaming(
        &self,
        prompt: &[u32],
        cfg: &CudaGenerationConfig,
        kv: &mut CudaKvCache,
        on_token: &mut dyn FnMut(u32, usize) -> bool,
    ) -> Result<CudaGenerationOutput, String> {
        if prompt.is_empty() {
            return Err("generate_streaming requires at least 1 prompt token".to_string());
        }
        let t0 = std::time::Instant::now();
        let mut pos = kv.seq_len;
        let last_idx = prompt.len() - 1;
        for (idx, &tok) in prompt.iter().enumerate() {
            if idx < last_idx {
                self.forward_token_prefill(tok, pos, kv)?;
                pos += 1;
            }
        }

        let mut logits = self.forward_token(prompt[last_idx], pos, kv)?;
        let mut pos = pos + 1;
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut sampler = Sampler::new(cfg.sampling.seed);
        let mut generated = Vec::with_capacity(cfg.max_new_tokens);

        for step in 0..cfg.max_new_tokens {
            let next_tok = sampler.sample(&logits, &cfg.sampling);
            generated.push(next_tok);
            let keep_going = on_token(next_tok, step);
            if !keep_going || cfg.stop_token_ids.contains(&next_tok) {
                break;
            }
            if step + 1 >= cfg.max_new_tokens || pos >= kv.max_ctx {
                break;
            }
            logits = self.forward_token(next_tok, pos, kv)?;
            pos += 1;
        }

        Ok(CudaGenerationOutput {
            prompt_tokens: prompt.len(),
            generated_tokens: generated,
            final_logits: logits,
            ttft_ms,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
