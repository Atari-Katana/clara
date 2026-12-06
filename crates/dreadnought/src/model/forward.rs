use super::weights::{ForwardOutput, TransformerModel};
use crate::kv::KvCache;

impl TransformerModel {
    /// Runs a single-token causal forward pass updating `kv` in place.
    pub fn forward_token(&self, token_id: u32, pos: usize, kv: &mut dyn KvCache) -> Vec<f32> {
        self.forward_token_with_hidden(token_id, pos, kv, &[])
            .logits
    }

    /// Runs a single-token causal forward pass and optionally captures post-layer hidden states.
    pub fn forward_token_with_hidden(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut dyn KvCache,
        capture_layers: &[usize],
    ) -> ForwardOutput {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let tid = token_id as usize;
        assert!(tid < cfg.vocab_size, "token_id {tid} >= vocab_size");
        assert!(pos < cfg.max_seq_len, "pos {pos} >= max_seq_len");
        assert_eq!(
            kv.num_layers(),
            cfg.num_layers,
            "KvCache num_layers mismatch: expected {}, got {}",
            cfg.num_layers,
            kv.num_layers()
        );
        assert_eq!(
            kv.num_kv_heads(),
            cfg.num_kv_heads,
            "KvCache num_kv_heads mismatch: expected {}, got {}",
            cfg.num_kv_heads,
            kv.num_kv_heads()
        );
        assert_eq!(
            kv.head_dim(),
            cfg.head_dim,
            "KvCache head_dim mismatch: expected {}, got {}",
            cfg.head_dim,
            kv.head_dim()
        );
        for &target_layer in capture_layers {
            assert!(
                target_layer < cfg.num_layers,
                "capture_layer {target_layer} >= num_layers {}",
                cfg.num_layers
            );
        }

        let mut x = self.embed_tokens[tid * h..(tid + 1) * h].to_vec();
        let mut captured_hidden = vec![Vec::new(); capture_layers.len()];

        let mut norm_buf = vec![0.0f32; h];
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut all_k = Vec::new();
        let mut all_v = Vec::new();
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_proj = vec![0.0f32; h];
        let mut gate = vec![0.0f32; cfg.intermediate_size];
        let mut up = vec![0.0f32; cfg.intermediate_size];
        let mut ffn_proj = vec![0.0f32; h];

        let group_size = cfg.num_heads / cfg.num_kv_heads;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut head_norm_buf = vec![0.0f32; cfg.head_dim];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.attn_norm, cfg.rms_norm_eps, &mut norm_buf);

            matvec(&layer.wq, &norm_buf, q_dim, h, &mut q);
            matvec(&layer.wk, &norm_buf, kv_dim, h, &mut k);
            matvec(&layer.wv, &norm_buf, kv_dim, h, &mut v);

            if let Some(ref q_norm) = layer.q_norm {
                for head in 0..cfg.num_heads {
                    let slice = &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                    rms_norm(slice, q_norm, cfg.rms_norm_eps, &mut head_norm_buf);
                    slice.copy_from_slice(&head_norm_buf);
                }
            }
            if let Some(ref k_norm) = layer.k_norm {
                for head in 0..cfg.num_kv_heads {
                    let slice = &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                    rms_norm(slice, k_norm, cfg.rms_norm_eps, &mut head_norm_buf);
                    slice.copy_from_slice(&head_norm_buf);
                }
            }

            apply_rope(
                &mut q,
                cfg.num_heads,
                cfg.head_dim,
                pos,
                cfg.rope_theta,
                cfg.rope_neox,
            );
            apply_rope(
                &mut k,
                cfg.num_kv_heads,
                cfg.head_dim,
                pos,
                cfg.rope_theta,
                cfg.rope_neox,
            );

            kv.append(layer_idx, &k, &v);
            kv.read_layer(layer_idx, &mut all_k, &mut all_v);

            let total_len = all_k.len() / kv_dim;
            attn_out.fill(0.0);

            for head in 0..cfg.num_heads {
                let kv_head = head / group_size;
                let q_head = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let mut scores = vec![0.0f32; total_len];
                let mut max_score = f32::NEG_INFINITY;

                for (t, score) in scores.iter_mut().enumerate().take(total_len) {
                    let k_offset = t * kv_dim + kv_head * cfg.head_dim;
                    let k_vec = &all_k[k_offset..k_offset + cfg.head_dim];
                    let mut dot = 0.0f32;
                    for d in 0..cfg.head_dim {
                        dot += q_head[d] * k_vec[d];
                    }
                    let s = dot * scale;
                    *score = s;
                    if s > max_score {
                        max_score = s;
                    }
                }

                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    let e = (*s - max_score).exp();
                    *s = e;
                    sum_exp += e;
                }
                let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

                let out_head = &mut attn_out[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                for (t, &score) in scores.iter().enumerate().take(total_len) {
                    let w = score * inv_sum;
                    let v_offset = t * kv_dim + kv_head * cfg.head_dim;
                    let v_vec = &all_v[v_offset..v_offset + cfg.head_dim];
                    for d in 0..cfg.head_dim {
                        out_head[d] += w * v_vec[d];
                    }
                }
            }

            matvec(&layer.wo, &attn_out, h, q_dim, &mut o_proj);
            for i in 0..h {
                x[i] += o_proj[i];
            }

            rms_norm(&x, &layer.ffn_norm, cfg.rms_norm_eps, &mut norm_buf);
            matvec(&layer.w_gate, &norm_buf, cfg.intermediate_size, h, &mut gate);
            matvec(&layer.w_up, &norm_buf, cfg.intermediate_size, h, &mut up);
            for i in 0..cfg.intermediate_size {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            matvec(&layer.w_down, &gate, h, cfg.intermediate_size, &mut ffn_proj);
            for i in 0..h {
                x[i] += ffn_proj[i];
            }

            for (cap_idx, &target_layer) in capture_layers.iter().enumerate() {
                if target_layer == layer_idx {
                    captured_hidden[cap_idx] = x.clone();
                }
            }
        }

        rms_norm(&x, &self.final_norm, cfg.rms_norm_eps, &mut norm_buf);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        matvec(&self.lm_head, &norm_buf, cfg.vocab_size, h, &mut logits);

        ForwardOutput {
            logits,
            captured_hidden,
        }
    }
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq_sum = 0.0f32;
    for &v in x {
        sq_sum += v * v;
    }
    let inv_rms = 1.0 / (sq_sum / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    if rows * cols >= 262_144 && rows >= 64 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
            .min(rows);
        if n_threads > 1 {
            let chunk_rows = rows.div_ceil(n_threads);
            std::thread::scope(|s| {
                for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    let r_start = chunk_idx * chunk_rows;
                    let w_slice = &w[r_start * cols..(r_start + out_chunk.len()) * cols];
                    s.spawn(move || {
                        for (local_r, out_val) in out_chunk.iter_mut().enumerate() {
                            let row = &w_slice[local_r * cols..(local_r + 1) * cols];
                            let mut acc = 0.0f32;
                            for c in 0..cols {
                                acc += row[c] * x[c];
                            }
                            *out_val = acc;
                        }
                    });
                }
            });
            return;
        }
    }
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

pub(super) fn apply_rope(
    x: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    rope_neox: bool,
) {
    let half = head_dim / 2;
    for head in 0..num_heads {
        let slice = &mut x[head * head_dim..(head + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = (pos as f32) * freq;
            let (sin, cos) = angle.sin_cos();
            if rope_neox {
                let x0 = slice[i];
                let x1 = slice[i + half];
                slice[i] = x0 * cos - x1 * sin;
                slice[i + half] = x0 * sin + x1 * cos;
            } else {
                let x0 = slice[2 * i];
                let x1 = slice[2 * i + 1];
                slice[2 * i] = x0 * cos - x1 * sin;
                slice[2 * i + 1] = x0 * sin + x1 * cos;
            }
        }
    }
}
