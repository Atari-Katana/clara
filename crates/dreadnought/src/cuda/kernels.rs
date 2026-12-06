use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaModule};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};

const CUDA_KERNEL_SRC: &str = r#"
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float val) {
    unsigned int u = __float_as_uint(val);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return (unsigned short)((u >> 16) | 0x0040U);
    }
    unsigned int rounding_bias = 0x7fffU + ((u >> 16) & 1U);
    return (unsigned short)((u + rounding_bias) >> 16);
}

extern "C" __global__ void embed_bf16_to_f32(
    const unsigned short* __restrict__ embed_table,
    unsigned int token_id,
    float* __restrict__ out,
    int hidden_size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden_size) {
        size_t idx = (size_t)token_id * (size_t)hidden_size + (size_t)i;
        out[i] = bf16_to_f32(embed_table[idx]);
    }
}

extern "C" __global__ void rms_norm_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    unsigned short* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float s_sum[256];
    int tid = threadIdx.x;
    float local_sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        local_sum += v * v;
    }
    s_sum[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(s_sum[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        float normed = x[i] * inv_rms * weight[i];
        out[i] = f32_to_bf16(normed);
    }
}

extern "C" __global__ void qk_norm_and_rope_bf16(
    unsigned short* __restrict__ x,
    const float* __restrict__ norm_w,
    int has_norm,
    int num_heads,
    int head_dim,
    int pos,
    float rope_theta,
    float eps,
    int rope_neox
) {
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_head = smem + blockDim.x;

    int head = blockIdx.x;
    if (head >= num_heads) {
        return;
    }
    int tid = threadIdx.x;
    size_t head_off = (size_t)head * (size_t)head_dim;

    float local_sq = 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float v = bf16_to_f32(x[head_off + (size_t)d]);
        s_head[d] = v;
        local_sq += v * v;
    }

    if (has_norm != 0) {
        s_red[tid] = local_sq;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_red[tid] += s_red[tid + stride];
            }
            __syncthreads();
        }
        float inv_rms = rsqrtf(s_red[0] / (float)head_dim + eps);
        for (int d = tid; d < head_dim; d += blockDim.x) {
            s_head[d] = s_head[d] * inv_rms * norm_w[d];
        }
    }
    __syncthreads();

    int half_dim = head_dim >> 1;
    for (int i = tid; i < half_dim; i += blockDim.x) {
        float freq = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
        float angle = (float)pos * freq;
        float s, c;
        sincosf(angle, &s, &c);
        if (rope_neox != 0) {
            float x0 = s_head[i];
            float x1 = s_head[i + half_dim];
            x[head_off + (size_t)i] = f32_to_bf16(x0 * c - x1 * s);
            x[head_off + (size_t)(i + half_dim)] = f32_to_bf16(x0 * s + x1 * c);
        } else {
            float x0 = s_head[2 * i];
            float x1 = s_head[2 * i + 1];
            x[head_off + (size_t)(2 * i)] = f32_to_bf16(x0 * c - x1 * s);
            x[head_off + (size_t)(2 * i + 1)] = f32_to_bf16(x0 * s + x1 * c);
        }
    }
}

extern "C" __global__ void kv_cache_write_bf16(
    const unsigned short* __restrict__ k_in,
    const unsigned short* __restrict__ v_in,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    int kv_dim,
    int pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        size_t dst = (size_t)pos * (size_t)kv_dim + (size_t)i;
        k_cache[dst] = k_in[i];
        v_cache[dst] = v_in[i];
    }
}

extern "C" __global__ void gqa_attention_decode_bf16(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    unsigned short* __restrict__ attn_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int seq_len,
    float scale
) {
    extern __shared__ float smem[];
    float* s_q = smem;
    float* s_out = smem + head_dim;
    float* s_red = s_out + head_dim;

    int head = blockIdx.x;
    if (head >= num_heads) {
        return;
    }
    int tid = threadIdx.x;
    int group_size = num_heads / num_kv_heads;
    int kv_head = head / group_size;
    int kv_dim = num_kv_heads * head_dim;
    size_t q_off = (size_t)head * (size_t)head_dim;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = bf16_to_f32(q[q_off + (size_t)d]);
        s_out[d] = 0.0f;
    }
    __syncthreads();

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        size_t kv_off = (size_t)t * (size_t)kv_dim + (size_t)kv_head * (size_t)head_dim;
        float partial = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            partial += s_q[d] * bf16_to_f32(k_cache[kv_off + (size_t)d]);
        }
        s_red[tid] = partial;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_red[tid] += s_red[tid + stride];
            }
            __syncthreads();
        }

        float score = s_red[0] * scale;
        float m_new = fmaxf(m_i, score);
        float exp_old = (l_i == 0.0f) ? 0.0f : expf(m_i - m_new);
        float exp_cur = expf(score - m_new);
        float l_new = l_i * exp_old + exp_cur;

        for (int d = tid; d < head_dim; d += blockDim.x) {
            float v_val = bf16_to_f32(v_cache[kv_off + (size_t)d]);
            s_out[d] = s_out[d] * exp_old + exp_cur * v_val;
        }
        m_i = m_new;
        l_i = l_new;
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        attn_out[q_off + (size_t)d] = f32_to_bf16(s_out[d] * inv_l);
    }
}

extern "C" __global__ void residual_add_bf16_to_f32(
    float* __restrict__ x,
    const unsigned short* __restrict__ delta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += bf16_to_f32(delta[i]);
    }
}

extern "C" __global__ void swiglu_bf16(
    unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = bf16_to_f32(gate[i]);
        float u = bf16_to_f32(up[i]);
        float silu = g / (1.0f + expf(-g));
        gate[i] = f32_to_bf16(silu * u);
    }
}
"#;

pub(super) struct CudaKernels {
    _module: Arc<CudaModule>,
    pub(super) embed_bf16_to_f32: CudaFunction,
    pub(super) rms_norm_f32_to_bf16: CudaFunction,
    pub(super) qk_norm_and_rope_bf16: CudaFunction,
    pub(super) kv_cache_write_bf16: CudaFunction,
    pub(super) gqa_attention_decode_bf16: CudaFunction,
    pub(super) residual_add_bf16_to_f32: CudaFunction,
    pub(super) swiglu_bf16: CudaFunction,
}

impl CudaKernels {
    pub(super) fn compile(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| format!("failed to query CUDA compute capability: {e}"))?;
        let arch_opt = format!("--gpu-architecture=compute_{major}{minor}");
        let ptx = compile_ptx_with_opts(
            CUDA_KERNEL_SRC,
            CompileOptions {
                options: vec![arch_opt],
                ..Default::default()
            },
        )
        .or_else(|_| compile_ptx_with_opts(CUDA_KERNEL_SRC, CompileOptions::default()))
        .map_err(|e| format!("NVRTC kernel compilation failed: {e}"))?;

        let module = ctx
            .load_module(ptx)
            .map_err(|e| format!("failed to load NVRTC PTX module: {e}"))?;

        let load_fn = |name: &str| -> Result<CudaFunction, String> {
            module
                .load_function(name)
                .map_err(|e| format!("failed to load CUDA kernel '{name}': {e}"))
        };

        Ok(Self {
            embed_bf16_to_f32: load_fn("embed_bf16_to_f32")?,
            rms_norm_f32_to_bf16: load_fn("rms_norm_f32_to_bf16")?,
            qk_norm_and_rope_bf16: load_fn("qk_norm_and_rope_bf16")?,
            kv_cache_write_bf16: load_fn("kv_cache_write_bf16")?,
            gqa_attention_decode_bf16: load_fn("gqa_attention_decode_bf16")?,
            residual_add_bf16_to_f32: load_fn("residual_add_bf16_to_f32")?,
            swiglu_bf16: load_fn("swiglu_bf16")?,
            _module: module,
        })
    }
}
