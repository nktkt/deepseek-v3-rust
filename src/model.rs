//! DeepSeek-V3 Transformer Model
//!
//! Complete Rust implementation of the DeepSeek-V3 architecture including:
//! - Multi-Head Latent Attention (MLA)
//! - Mixture of Experts (MoE)
//! - YaRN rotary positional embeddings
//! - FP8 quantization support

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn as nn;
use serde::Deserialize;

use crate::distributed::DistributedContext;
use crate::kernel::{act_quant, fp8_gemm, weight_dequant};

// ---------------------------------------------------------------------------
// Global configuration (single-process defaults)
// ---------------------------------------------------------------------------
pub const BLOCK_SIZE: usize = 128;

/// Attention implementation mode
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttnImpl {
    Naive,
    Absorb,
}

/// GEMM implementation mode (Python model.py global)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GemmImpl {
    Bf16,
    Fp8,
}

/// Runtime configuration threaded through all forward methods.
/// Replaces Python's module-level globals.
pub struct RuntimeConfig<'a> {
    pub gemm_impl: GemmImpl,
    pub attn_impl: AttnImpl,
    pub dist: &'a DistributedContext,
}

// ---------------------------------------------------------------------------
// ModelArgs
// ---------------------------------------------------------------------------
/// Model hyperparameters loaded from a JSON config file.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelArgs {
    #[serde(default = "default_max_batch_size")]
    pub max_batch_size: usize,
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
    #[serde(default = "default_dtype")]
    pub dtype: String,
    #[serde(default)]
    pub scale_fmt: Option<String>,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_dim")]
    pub dim: usize,
    #[serde(default = "default_inter_dim")]
    pub inter_dim: usize,
    #[serde(default = "default_moe_inter_dim")]
    pub moe_inter_dim: usize,
    #[serde(default = "default_n_layers")]
    pub n_layers: usize,
    #[serde(default = "default_n_dense_layers")]
    pub n_dense_layers: usize,
    #[serde(default = "default_n_heads")]
    pub n_heads: usize,
    #[serde(default = "default_n_routed_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "default_n_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default = "default_n_activated_experts")]
    pub n_activated_experts: usize,
    #[serde(default = "default_n_expert_groups")]
    pub n_expert_groups: usize,
    #[serde(default = "default_n_limited_groups")]
    pub n_limited_groups: usize,
    #[serde(default = "default_score_func")]
    pub score_func: String,
    #[serde(default = "default_route_scale")]
    pub route_scale: f64,
    #[serde(default)]
    pub q_lora_rank: usize,
    #[serde(default = "default_kv_lora_rank")]
    pub kv_lora_rank: usize,
    #[serde(default = "default_qk_nope_head_dim")]
    pub qk_nope_head_dim: usize,
    #[serde(default = "default_qk_rope_head_dim")]
    pub qk_rope_head_dim: usize,
    #[serde(default = "default_v_head_dim")]
    pub v_head_dim: usize,
    #[serde(default = "default_original_seq_len")]
    pub original_seq_len: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_rope_factor")]
    pub rope_factor: f64,
    #[serde(default = "default_beta_fast")]
    pub beta_fast: usize,
    #[serde(default = "default_beta_slow")]
    pub beta_slow: usize,
    #[serde(default = "default_mscale")]
    pub mscale: f64,
}

fn default_max_batch_size() -> usize { 8 }
fn default_max_seq_len() -> usize { 4096 * 4 }
fn default_dtype() -> String { "bf16".into() }
fn default_vocab_size() -> usize { 102400 }
fn default_dim() -> usize { 2048 }
fn default_inter_dim() -> usize { 10944 }
fn default_moe_inter_dim() -> usize { 1408 }
fn default_n_layers() -> usize { 27 }
fn default_n_dense_layers() -> usize { 1 }
fn default_n_heads() -> usize { 16 }
fn default_n_routed_experts() -> usize { 64 }
fn default_n_shared_experts() -> usize { 2 }
fn default_n_activated_experts() -> usize { 6 }
fn default_n_expert_groups() -> usize { 1 }
fn default_n_limited_groups() -> usize { 1 }
fn default_score_func() -> String { "softmax".into() }
fn default_route_scale() -> f64 { 1.0 }
fn default_kv_lora_rank() -> usize { 512 }
fn default_qk_nope_head_dim() -> usize { 128 }
fn default_qk_rope_head_dim() -> usize { 64 }
fn default_v_head_dim() -> usize { 128 }
fn default_original_seq_len() -> usize { 4096 }
fn default_rope_theta() -> f64 { 10000.0 }
fn default_rope_factor() -> f64 { 40.0 }
fn default_beta_fast() -> usize { 32 }
fn default_beta_slow() -> usize { 1 }
fn default_mscale() -> f64 { 1.0 }

impl ModelArgs {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn weight_dtype(&self) -> DType {
        if self.dtype == "fp8" {
            DType::U8
        } else {
            DType::BF16
        }
    }
}

// ---------------------------------------------------------------------------
// Linear layers
// ---------------------------------------------------------------------------

/// Custom linear layer with support for quantized weights.
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub scale: Option<Tensor>,
    pub scale_fmt: Option<String>,
}

impl Linear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        weight_dtype: DType,
        device: &Device,
        scale_fmt: Option<String>,
    ) -> Result<Self> {
        let weight = Tensor::zeros((out_features, in_features), weight_dtype, device)?;
        let scale = if weight_dtype == DType::U8 {
            Some(Tensor::ones(
                (
                    (out_features + BLOCK_SIZE - 1) / BLOCK_SIZE,
                    (in_features + BLOCK_SIZE - 1) / BLOCK_SIZE,
                ),
                DType::F32,
                device,
            )?)
        } else {
            None
        };
        let bias = if has_bias {
            Some(Tensor::zeros(out_features, DType::BF16, device)?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            scale,
            scale_fmt,
        })
    }

    pub fn forward(&self, x: &Tensor, gemm_impl: GemmImpl) -> Result<Tensor> {
        linear_fn(
            x,
            &self.weight,
            self.bias.as_ref(),
            self.scale.as_ref(),
            gemm_impl,
            self.scale_fmt.as_deref(),
        )
    }
}

/// Applies a linear transformation: y = xA^T + b
/// with optional FP8 dequantization or FP8 GEMM.
///
/// 3 paths (Python model.py:131-163):
/// 1. Non-quantized weight -> x.matmul(&w.t())
/// 2. FP8 weight + GemmImpl::Bf16 -> weight_dequant then matmul
/// 3. FP8 weight + GemmImpl::Fp8 -> act_quant(x) then fp8_gemm
pub fn linear_fn(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    scale: Option<&Tensor>,
    gemm_impl: GemmImpl,
    scale_fmt: Option<&str>,
) -> Result<Tensor> {
    let y = if weight.dtype() == DType::U8 {
        let s = scale.expect("FP8 weight requires scale tensor");
        match gemm_impl {
            GemmImpl::Bf16 => {
                // Path 2: dequantize weight to BF16 then standard matmul
                let w_deq = weight_dequant(weight, s, BLOCK_SIZE)?;
                x.matmul(&w_deq.t()?)?
            }
            GemmImpl::Fp8 => {
                // Path 3: quantize activations, then FP8 GEMM
                let (x_quant, x_scale) = act_quant(x, BLOCK_SIZE, scale_fmt)?;
                fp8_gemm(&x_quant, &x_scale, weight, s, BLOCK_SIZE)?
            }
        }
    } else {
        // Path 1: standard matmul
        x.matmul(&weight.t()?)?
    };
    match bias {
        Some(b) => y.broadcast_add(b),
        None => Ok(y),
    }
}

/// Column-parallel linear layer.
pub struct ColumnParallelLinear {
    pub inner: Linear,
}

impl ColumnParallelLinear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        weight_dtype: DType,
        device: &Device,
        world_size: usize,
        scale_fmt: Option<String>,
    ) -> Result<Self> {
        assert!(out_features % world_size == 0);
        let part_out = out_features / world_size;
        Ok(Self {
            inner: Linear::new(in_features, part_out, has_bias, weight_dtype, device, scale_fmt)?,
        })
    }

    pub fn forward(&self, x: &Tensor, gemm_impl: GemmImpl) -> Result<Tensor> {
        self.inner.forward(x, gemm_impl)
    }
}

/// Row-parallel linear layer.
///
/// BUG FIX: Python does `y = linear(x, self.weight)` (NO bias), then all_reduce,
/// then adds bias. The previous Rust code had double bias (inner.forward added bias,
/// then forward added it again). Fixed to call linear_fn with bias=None, all_reduce,
/// then add bias.
pub struct RowParallelLinear {
    pub inner: Linear,
}

impl RowParallelLinear {
    pub fn new(
        in_features: usize,
        out_features: usize,
        has_bias: bool,
        weight_dtype: DType,
        device: &Device,
        world_size: usize,
        scale_fmt: Option<String>,
    ) -> Result<Self> {
        assert!(in_features % world_size == 0);
        let part_in = in_features / world_size;
        Ok(Self {
            inner: Linear::new(part_in, out_features, has_bias, weight_dtype, device, scale_fmt)?,
        })
    }

    pub fn forward(&self, x: &Tensor, cfg: &RuntimeConfig) -> Result<Tensor> {
        // Call linear_fn WITHOUT bias (matching Python model.py:251-257)
        let mut y = linear_fn(
            x,
            &self.inner.weight,
            None, // bias applied AFTER all_reduce
            self.inner.scale.as_ref(),
            cfg.gemm_impl,
            self.inner.scale_fmt.as_deref(),
        )?;
        // All-reduce across ranks
        cfg.dist.all_reduce(&mut y)?;
        // Now add bias
        if let Some(bias) = self.inner.bias.as_ref() {
            y = y.broadcast_add(bias)?;
        }
        Ok(y)
    }
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------

pub struct ParallelEmbedding {
    pub weight: Tensor,
    pub dim: usize,
    pub vocab_start_idx: usize,
    pub vocab_end_idx: usize,
}

impl ParallelEmbedding {
    pub fn new(
        vocab_size: usize,
        dim: usize,
        world_size: usize,
        rank: usize,
        device: &Device,
    ) -> Result<Self> {
        let part_vocab_size = vocab_size / world_size;
        let vocab_start_idx = rank * part_vocab_size;
        let vocab_end_idx = vocab_start_idx + part_vocab_size;
        let weight = Tensor::zeros((part_vocab_size, dim), DType::BF16, device)?;
        Ok(Self {
            weight,
            dim,
            vocab_start_idx,
            vocab_end_idx,
        })
    }

    pub fn forward(&self, x: &Tensor, dist: &DistributedContext) -> Result<Tensor> {
        let dims = x.dims().to_vec();

        if !dist.is_distributed() {
            // Single-process: simple embedding lookup
            let flat = x.flatten_all()?.to_dtype(DType::U32)?;
            let embedded = self.weight.index_select(&flat, 0)?;
            let mut out_shape = dims;
            out_shape.push(self.dim);
            return embedded.reshape(out_shape);
        }

        // Multi-process: mask tokens outside this rank's range, embed, all_reduce
        let x_data: Vec<i64> = x.flatten_all()?.to_vec1()?;
        let device = x.device();
        let start = self.vocab_start_idx as i64;
        let end = self.vocab_end_idx as i64;

        let mut indices: Vec<u32> = Vec::with_capacity(x_data.len());
        let mut mask_flags: Vec<bool> = Vec::with_capacity(x_data.len());
        for &tok in &x_data {
            if tok >= start && tok < end {
                indices.push((tok - start) as u32);
                mask_flags.push(false);
            } else {
                indices.push(0);
                mask_flags.push(true);
            }
        }

        let idx_tensor = Tensor::from_vec(indices, x.shape(), device)?;
        let embedded = self.weight.index_select(&idx_tensor.flatten_all()?, 0)?;
        let mut out_shape = dims;
        out_shape.push(self.dim);
        let mut embedded = embedded.reshape(out_shape.as_slice())?;

        // Zero out masked positions
        let has_masked = mask_flags.iter().any(|&m| m);
        if has_masked {
            let mask_f: Vec<f32> = mask_flags
                .iter()
                .map(|&m| if m { 0.0 } else { 1.0 })
                .collect();
            let mut mask_shape = out_shape.clone();
            let last = mask_shape.len() - 1;
            mask_shape[last] = 1;
            let flat_len: usize = mask_flags.len();
            let mask = Tensor::from_vec(mask_f, (flat_len, 1), device)?
                .reshape(mask_shape.as_slice())?
                .to_dtype(embedded.dtype())?;
            embedded = embedded.broadcast_mul(&mask)?;
        }

        // All-reduce to combine partial embeddings from all ranks
        let mut result = embedded;
        dist.all_reduce(&mut result)?;
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

pub struct RMSNorm {
    pub weight: Tensor,
    eps: f64,
}

impl RMSNorm {
    pub fn new(dim: usize, eps: f64, device: &Device) -> Result<Self> {
        let weight = Tensor::ones(dim, DType::BF16, device)?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?;
        let variance = (&x_f32 * &x_f32)?.mean_keepdim(D::Minus1)?;
        let rms = variance.affine(1.0, self.eps)?.sqrt()?;
        let normed = x_f32.broadcast_div(&rms)?;
        normed.to_dtype(x.dtype())?.broadcast_mul(&self.weight)
    }
}

// ---------------------------------------------------------------------------
// Rotary Positional Embeddings (YaRN)
// ---------------------------------------------------------------------------

pub struct RotaryEmbedding {
    pub cos: Tensor,
    pub sin: Tensor,
}

pub fn precompute_freqs(args: &ModelArgs, device: &Device) -> Result<RotaryEmbedding> {
    let dim = args.qk_rope_head_dim;
    let seqlen = args.max_seq_len;
    let base = args.rope_theta;
    let factor = args.rope_factor;
    let beta_fast = args.beta_fast;
    let beta_slow = args.beta_slow;

    fn find_correction_dim(num_rotations: f64, dim: usize, base: f64, max_seq_len: usize) -> f64 {
        dim as f64 * (max_seq_len as f64 / (num_rotations * 2.0 * std::f64::consts::PI)).ln()
            / (2.0 * base.ln())
    }

    fn find_correction_range(low_rot: f64, high_rot: f64, dim: usize, base: f64, max_seq_len: usize) -> (usize, usize) {
        let low = find_correction_dim(low_rot, dim, base, max_seq_len).floor() as isize;
        let high = find_correction_dim(high_rot, dim, base, max_seq_len).ceil() as isize;
        (low.max(0) as usize, (high as usize).min(dim - 1))
    }

    let half_dim = dim / 2;
    let mut freqs_vec: Vec<f32> = Vec::with_capacity(half_dim);
    for i in 0..half_dim {
        freqs_vec.push((1.0 / base.powf(2.0 * i as f64 / dim as f64)) as f32);
    }

    if seqlen > args.original_seq_len {
        let (low, high) = find_correction_range(
            beta_fast as f64, beta_slow as f64, dim, base, args.original_seq_len,
        );
        for i in 0..half_dim {
            let ramp = if low == high {
                1.0
            } else {
                ((i as f64 - low as f64) / (high as f64 - low as f64)).clamp(0.0, 1.0)
            };
            let smooth = 1.0 - ramp;
            freqs_vec[i] =
                (freqs_vec[i] as f64 / factor * (1.0 - smooth) + freqs_vec[i] as f64 * smooth) as f32;
        }
    }

    let freqs = Tensor::new(freqs_vec.as_slice(), device)?;
    let t = Tensor::arange(0f32, seqlen as f32, device)?;
    let angles = t.unsqueeze(1)?.broadcast_mul(&freqs.unsqueeze(0)?)?;
    let cos = angles.cos()?;
    let sin = angles.sin()?;

    Ok(RotaryEmbedding { cos, sin })
}

/// Apply rotary positional embeddings.
/// x: [batch, seq_len, n_heads, rope_dim]
/// cos, sin: [seq_len, rope_dim/2]
pub fn apply_rotary_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let dims = x_f32.dims().to_vec();
    let last_dim = dims[dims.len() - 1];
    let half = last_dim / 2;

    // Reshape to [..., half, 2]
    let mut reshaped_dims = dims[..dims.len() - 1].to_vec();
    reshaped_dims.push(half);
    reshaped_dims.push(2);
    let x_reshaped = x_f32.reshape(reshaped_dims)?;

    let x_even = x_reshaped.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
    let x_odd = x_reshaped.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;

    // Broadcast cos/sin: [seq_len, half] -> [1, seq_len, 1, half]
    let cos_b = cos.unsqueeze(0)?.unsqueeze(2)?;
    let sin_b = sin.unsqueeze(0)?.unsqueeze(2)?;

    let y_even = (x_even.broadcast_mul(&cos_b)? - x_odd.broadcast_mul(&sin_b)?)?;
    let y_odd = (x_even.broadcast_mul(&sin_b)? + x_odd.broadcast_mul(&cos_b)?)?;

    // Interleave: stack on last dim then flatten
    let y_even = y_even.unsqueeze(D::Minus1)?;
    let y_odd = y_odd.unsqueeze(D::Minus1)?;
    let y = Tensor::cat(&[&y_even, &y_odd], D::Minus1)?;

    y.reshape(dims)?.to_dtype(dtype)
}

// ---------------------------------------------------------------------------
// KV Cache
// ---------------------------------------------------------------------------

pub struct MLACache {
    kv_cache: Option<Tensor>,
    pe_cache: Option<Tensor>,
    k_cache: Option<Tensor>,
    v_cache: Option<Tensor>,
}

impl MLACache {
    pub fn new_absorb(
        max_batch: usize,
        max_seq_len: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            kv_cache: Some(Tensor::zeros((max_batch, max_seq_len, kv_lora_rank), DType::BF16, device)?),
            pe_cache: Some(Tensor::zeros((max_batch, max_seq_len, qk_rope_head_dim), DType::BF16, device)?),
            k_cache: None,
            v_cache: None,
        })
    }

    pub fn new_naive(
        max_batch: usize,
        max_seq_len: usize,
        n_local_heads: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            kv_cache: None,
            pe_cache: None,
            k_cache: Some(Tensor::zeros((max_batch, max_seq_len, n_local_heads, qk_head_dim), DType::BF16, device)?),
            v_cache: Some(Tensor::zeros((max_batch, max_seq_len, n_local_heads, v_head_dim), DType::BF16, device)?),
        })
    }
}

// ---------------------------------------------------------------------------
// Multi-Head Latent Attention (MLA)
// ---------------------------------------------------------------------------

pub struct MLA {
    _dim: usize,
    n_local_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    softmax_scale: f64,

    wq: Option<ColumnParallelLinear>,
    wq_a: Option<Linear>,
    q_norm: Option<RMSNorm>,
    wq_b: Option<ColumnParallelLinear>,

    wkv_a: Linear,
    kv_norm: RMSNorm,
    wkv_b: ColumnParallelLinear,
    wo: RowParallelLinear,
}

impl MLA {
    pub fn new(args: &ModelArgs, device: &Device, world_size: usize, attn_impl: AttnImpl) -> Result<Self> {
        let _ = attn_impl; // stored at Transformer level, used in forward dispatch
        let n_local_heads = args.n_heads / world_size;
        let qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim;
        let weight_dtype = args.weight_dtype();
        let scale_fmt = args.scale_fmt.clone();

        let (wq, wq_a, q_norm, wq_b) = if args.q_lora_rank == 0 {
            (
                Some(ColumnParallelLinear::new(args.dim, args.n_heads * qk_head_dim, false, weight_dtype, device, world_size, scale_fmt.clone())?),
                None, None, None,
            )
        } else {
            (
                None,
                Some(Linear::new(args.dim, args.q_lora_rank, false, weight_dtype, device, scale_fmt.clone())?),
                Some(RMSNorm::new(args.q_lora_rank, 1e-6, device)?),
                Some(ColumnParallelLinear::new(args.q_lora_rank, args.n_heads * qk_head_dim, false, weight_dtype, device, world_size, scale_fmt.clone())?),
            )
        };

        let wkv_a = Linear::new(args.dim, args.kv_lora_rank + args.qk_rope_head_dim, false, weight_dtype, device, scale_fmt.clone())?;
        let kv_norm = RMSNorm::new(args.kv_lora_rank, 1e-6, device)?;
        let wkv_b = ColumnParallelLinear::new(
            args.kv_lora_rank,
            args.n_heads * (args.qk_nope_head_dim + args.v_head_dim),
            false, weight_dtype, device, world_size, scale_fmt.clone(),
        )?;
        let wo = RowParallelLinear::new(args.n_heads * args.v_head_dim, args.dim, false, weight_dtype, device, world_size, scale_fmt)?;

        let mut softmax_scale = (qk_head_dim as f64).powf(-0.5);
        if args.max_seq_len > args.original_seq_len {
            let mscale = 0.1 * args.mscale * (args.rope_factor).ln() + 1.0;
            softmax_scale *= mscale * mscale;
        }

        Ok(Self {
            _dim: args.dim,
            n_local_heads,
            q_lora_rank: args.q_lora_rank,
            kv_lora_rank: args.kv_lora_rank,
            qk_nope_head_dim: args.qk_nope_head_dim,
            qk_rope_head_dim: args.qk_rope_head_dim,
            qk_head_dim,
            v_head_dim: args.v_head_dim,
            softmax_scale,
            wq, wq_a, q_norm, wq_b,
            wkv_a, kv_norm, wkv_b, wo,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        x: &Tensor,
        start_pos: usize,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        cache: &mut MLACache,
        cfg: &RuntimeConfig,
    ) -> Result<Tensor> {
        let (bsz, seqlen, _) = x.dims3()?;
        let end_pos = start_pos + seqlen;
        let gemm = cfg.gemm_impl;

        let q = if self.q_lora_rank == 0 {
            self.wq.as_ref().unwrap().forward(x, gemm)?
        } else {
            let q_a = self.wq_a.as_ref().unwrap().forward(x, gemm)?;
            let q_normed = self.q_norm.as_ref().unwrap().forward(&q_a)?;
            self.wq_b.as_ref().unwrap().forward(&q_normed, gemm)?
        };

        let q = q.reshape((bsz, seqlen, self.n_local_heads, self.qk_head_dim))?;
        let q_nope = q.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let q_pe = q.narrow(D::Minus1, self.qk_nope_head_dim, self.qk_rope_head_dim)?;
        let q_pe = apply_rotary_emb(&q_pe, cos, sin)?;

        let kv_full = self.wkv_a.forward(x, gemm)?;
        let kv = kv_full.narrow(D::Minus1, 0, self.kv_lora_rank)?;
        let k_pe = kv_full.narrow(D::Minus1, self.kv_lora_rank, self.qk_rope_head_dim)?;
        let k_pe = apply_rotary_emb(&k_pe.unsqueeze(2)?, cos, sin)?;

        match cfg.attn_impl {
            AttnImpl::Naive => self.forward_naive(&q_nope, &q_pe, &kv, &k_pe, bsz, seqlen, start_pos, end_pos, mask, cache, cfg),
            AttnImpl::Absorb => self.forward_absorb(&q_nope, &q_pe, &kv, &k_pe, bsz, seqlen, start_pos, end_pos, mask, cache, cfg),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_naive(
        &self, q_nope: &Tensor, q_pe: &Tensor, kv: &Tensor, k_pe: &Tensor,
        bsz: usize, seqlen: usize, start_pos: usize, end_pos: usize,
        mask: Option<&Tensor>, cache: &mut MLACache, cfg: &RuntimeConfig,
    ) -> Result<Tensor> {
        let q = Tensor::cat(&[q_nope, q_pe], D::Minus1)?;

        let kv_normed = self.kv_norm.forward(kv)?;
        let kv_proj = self.wkv_b.forward(&kv_normed, cfg.gemm_impl)?;
        let kv_proj = kv_proj.reshape((bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim))?;
        let k_nope = kv_proj.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let v = kv_proj.narrow(D::Minus1, self.qk_nope_head_dim, self.v_head_dim)?;

        let k_pe_expanded = k_pe.broadcast_as((bsz, seqlen, self.n_local_heads, self.qk_rope_head_dim))?;
        let k = Tensor::cat(&[&k_nope, &k_pe_expanded], D::Minus1)?;

        // Update caches (in-place)
        let k_c = cache.k_cache.as_ref().unwrap();
        let v_c = cache.v_cache.as_ref().unwrap();
        k_c.slice_set(&k, 1, start_pos)?;
        v_c.slice_set(&v, 1, start_pos)?;

        let k_cached = k_c.narrow(0, 0, bsz)?.narrow(1, 0, end_pos)?;
        let v_cached = v_c.narrow(0, 0, bsz)?.narrow(1, 0, end_pos)?;

        // scores: einsum("bshd,bthd->bsht")
        let q_t = q.transpose(1, 2)?;                     // [B, H, S, D]
        let k_t = k_cached.transpose(1, 2)?.transpose(2, 3)?; // [B, H, D, T]
        let scores = (q_t.matmul(&k_t)? * self.softmax_scale)?;

        let scores = if let Some(m) = mask {
            scores.broadcast_add(&m.unsqueeze(0)?.unsqueeze(0)?)?
        } else {
            scores
        };

        let scores = nn::ops::softmax(&scores, D::Minus1)?.to_dtype(q_nope.dtype())?;

        // output: einsum("bsht,bthd->bshd")
        let v_t = v_cached.transpose(1, 2)?; // [B, H, T, D]
        let output = scores.matmul(&v_t)?.transpose(1, 2)?; // [B, S, H, D]
        let output = output.flatten_from(2)?;

        self.wo.forward(&output, cfg)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_absorb(
        &self, q_nope: &Tensor, q_pe: &Tensor, kv: &Tensor, k_pe: &Tensor,
        bsz: usize, _seqlen: usize, start_pos: usize, end_pos: usize,
        mask: Option<&Tensor>, cache: &mut MLACache, cfg: &RuntimeConfig,
    ) -> Result<Tensor> {
        // Get wkv_b weight, dequantized if necessary
        let wkv_b_weight = {
            let w = &self.wkv_b.inner.weight;
            if let Some(s) = &self.wkv_b.inner.scale {
                weight_dequant(w, s, BLOCK_SIZE)?
            } else {
                w.clone()
            }
        };

        // [n_local_heads * (nope + v), kv_lora_rank] -> [n_local_heads, nope + v, kv_lora_rank]
        let wkv_b = wkv_b_weight.reshape((
            self.n_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        ))?;

        let wkv_b_nope = wkv_b.narrow(1, 0, self.qk_nope_head_dim)?;

        // q_absorbed = einsum("bshd,hdc->bshc")
        // q_nope:[B,S,H,D]->[B,H,S,D], wkv_b_nope:[H,D,C]->[1,H,D,C]
        let q_nope_t = q_nope.to_dtype(DType::F32)?.transpose(1, 2)?;
        let wkv_b_nope_f32 = wkv_b_nope.to_dtype(DType::F32)?.unsqueeze(0)?;
        let q_absorbed = q_nope_t.matmul(&wkv_b_nope_f32)?.transpose(1, 2)?; // [B,S,H,C]

        // Update caches (in-place)
        let kv_normed = self.kv_norm.forward(kv)?;
        let kv_c = cache.kv_cache.as_ref().unwrap();
        let pe_c = cache.pe_cache.as_ref().unwrap();
        kv_c.slice_set(&kv_normed, 1, start_pos)?;
        pe_c.slice_set(&k_pe.squeeze(2)?, 1, start_pos)?;

        let kv_cached = kv_c.narrow(0, 0, bsz)?.narrow(1, 0, end_pos)?;
        let pe_cached = pe_c.narrow(0, 0, bsz)?.narrow(1, 0, end_pos)?;

        // scores_kv = einsum("bshc,btc->bsht")
        let q_abs_t = q_absorbed.to_dtype(DType::F32)?.transpose(1, 2)?; // [B,H,S,C]
        let kv_c_t = kv_cached.to_dtype(DType::F32)?.unsqueeze(1)?.transpose(2, 3)?; // [B,1,C,T]
        let scores_kv = q_abs_t.matmul(&kv_c_t)?;

        // scores_pe = einsum("bshr,btr->bsht")
        let q_pe_t = q_pe.to_dtype(DType::F32)?.transpose(1, 2)?; // [B,H,S,R]
        let pe_c_t = pe_cached.to_dtype(DType::F32)?.unsqueeze(1)?.transpose(2, 3)?; // [B,1,R,T]
        let scores_pe = q_pe_t.matmul(&pe_c_t)?;

        let scores = ((scores_kv + scores_pe)? * self.softmax_scale)?;

        let scores = if let Some(m) = mask {
            scores.broadcast_add(&m.unsqueeze(0)?.unsqueeze(0)?)?
        } else {
            scores
        };

        let scores = nn::ops::softmax(&scores, D::Minus1)?.to_dtype(q_nope.dtype())?;

        // output = einsum("bsht,btc->bshc")
        let scores_f32 = scores.to_dtype(DType::F32)?;
        let kv_c_f = kv_cached.to_dtype(DType::F32)?.unsqueeze(1)?; // [B,1,T,C]
        let x_absorbed = scores_f32.matmul(&kv_c_f)?.to_dtype(DType::F32)?; // [B,H,S,C]

        // x_out = einsum("bshc,hdc->bshd")
        let wkv_b_v = wkv_b.narrow(1, self.qk_nope_head_dim, self.v_head_dim)?;
        let wkv_b_v_t = wkv_b_v.to_dtype(DType::F32)?.transpose(1, 2)?.unsqueeze(0)?; // [1,H,C,D]
        let x_out = x_absorbed.matmul(&wkv_b_v_t)?; // [B,H,S,D]
        let x_out = x_out.transpose(1, 2)?.to_dtype(q_nope.dtype())?.flatten_from(2)?;

        self.wo.forward(&x_out, cfg)
    }
}

// ---------------------------------------------------------------------------
// MLP (SwiGLU)
// ---------------------------------------------------------------------------

pub struct MLP {
    w1: ColumnParallelLinear,
    w2: RowParallelLinear,
    w3: ColumnParallelLinear,
}

impl MLP {
    pub fn new(dim: usize, inter_dim: usize, weight_dtype: DType, device: &Device, world_size: usize, scale_fmt: Option<String>) -> Result<Self> {
        Ok(Self {
            w1: ColumnParallelLinear::new(dim, inter_dim, false, weight_dtype, device, world_size, scale_fmt.clone())?,
            w2: RowParallelLinear::new(inter_dim, dim, false, weight_dtype, device, world_size, scale_fmt.clone())?,
            w3: ColumnParallelLinear::new(dim, inter_dim, false, weight_dtype, device, world_size, scale_fmt)?,
        })
    }

    pub fn forward(&self, x: &Tensor, cfg: &RuntimeConfig) -> Result<Tensor> {
        let gate = nn::ops::silu(&self.w1.forward(x, cfg.gemm_impl)?)?;
        let up = self.w3.forward(x, cfg.gemm_impl)?;
        self.w2.forward(&(gate * up)?, cfg)
    }
}

// ---------------------------------------------------------------------------
// Gate (MoE Routing)
// ---------------------------------------------------------------------------

pub struct Gate {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    topk: usize,
    n_groups: usize,
    topk_groups: usize,
    score_func: String,
    route_scale: f64,
    n_routed_experts: usize,
}

impl Gate {
    pub fn new(args: &ModelArgs, device: &Device) -> Result<Self> {
        let weight = Tensor::zeros((args.n_routed_experts, args.dim), DType::BF16, device)?;
        let bias = if args.dim == 7168 {
            Some(Tensor::zeros(args.n_routed_experts, DType::F32, device)?)
        } else {
            None
        };
        Ok(Self {
            weight, bias,
            topk: args.n_activated_experts,
            n_groups: args.n_expert_groups,
            topk_groups: args.n_limited_groups,
            score_func: args.score_func.clone(),
            route_scale: args.route_scale,
            n_routed_experts: args.n_routed_experts,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        let batch_size = x.dims()[0];

        // Gate uses raw matmul (not a Linear layer), no FP8 path needed
        let scores = x.matmul(&self.weight.t()?)?;
        let scores = if self.score_func == "softmax" {
            nn::ops::softmax(&scores.to_dtype(DType::F32)?, D::Minus1)?
        } else {
            nn::ops::sigmoid(&scores)?.to_dtype(DType::F32)?
        };

        let original_scores = scores.clone();
        let mut scores_for_routing = if let Some(bias) = &self.bias {
            scores.broadcast_add(bias)?
        } else {
            scores
        };

        if self.n_groups > 1 {
            let experts_per_group = self.n_routed_experts / self.n_groups;
            scores_for_routing = scores_for_routing.reshape((batch_size, self.n_groups, experts_per_group))?;

            let group_scores = if self.bias.is_none() {
                scores_for_routing.max(D::Minus1)?
            } else {
                let gs = topk_last_dim(&scores_for_routing, 2)?;
                gs.0.sum(D::Minus1)?
            };

            let (_, top_group_indices) = topk_last_dim(&group_scores, self.topk_groups)?;
            scores_for_routing = mask_non_selected_groups(
                &scores_for_routing, &top_group_indices, batch_size, self.n_groups,
            )?;
            scores_for_routing = scores_for_routing.flatten_from(1)?;
        }

        let (_, expert_indices) = topk_last_dim(&scores_for_routing, self.topk)?;
        let weights = gather_2d(&original_scores, &expert_indices)?;

        let weights = if self.score_func == "sigmoid" {
            let sum = weights.sum_keepdim(D::Minus1)?;
            weights.broadcast_div(&sum)?
        } else {
            weights
        };

        let weights = (weights * self.route_scale)?.to_dtype(x.dtype())?;
        Ok((weights, expert_indices))
    }
}

// ---------------------------------------------------------------------------
// Expert
// ---------------------------------------------------------------------------

pub struct Expert {
    w1: Linear,
    w2: Linear,
    w3: Linear,
}

impl Expert {
    pub fn new(dim: usize, inter_dim: usize, weight_dtype: DType, device: &Device, scale_fmt: Option<String>) -> Result<Self> {
        Ok(Self {
            w1: Linear::new(dim, inter_dim, false, weight_dtype, device, scale_fmt.clone())?,
            w2: Linear::new(inter_dim, dim, false, weight_dtype, device, scale_fmt.clone())?,
            w3: Linear::new(dim, inter_dim, false, weight_dtype, device, scale_fmt)?,
        })
    }

    pub fn forward(&self, x: &Tensor, gemm_impl: GemmImpl) -> Result<Tensor> {
        let gate = nn::ops::silu(&self.w1.forward(x, gemm_impl)?)?;
        let up = self.w3.forward(x, gemm_impl)?;
        self.w2.forward(&(gate * up)?, gemm_impl)
    }
}

// ---------------------------------------------------------------------------
// Mixture of Experts (MoE)
// ---------------------------------------------------------------------------

pub struct MoE {
    dim: usize,
    pub n_routed_experts: usize,
    n_activated_experts: usize,
    pub gate: Gate,
    pub experts: Vec<Option<Expert>>,
    pub shared_experts: MLP,
}

impl MoE {
    pub fn new(args: &ModelArgs, device: &Device, world_size: usize, rank: usize) -> Result<Self> {
        let n_local_experts = args.n_routed_experts / world_size;
        let experts_start = rank * n_local_experts;
        let experts_end = experts_start + n_local_experts;
        let weight_dtype = args.weight_dtype();
        let scale_fmt = args.scale_fmt.clone();

        let mut experts = Vec::with_capacity(args.n_routed_experts);
        for i in 0..args.n_routed_experts {
            if i >= experts_start && i < experts_end {
                experts.push(Some(Expert::new(args.dim, args.moe_inter_dim, weight_dtype, device, scale_fmt.clone())?));
            } else {
                experts.push(None);
            }
        }

        let shared_experts = MLP::new(args.dim, args.n_shared_experts * args.moe_inter_dim, weight_dtype, device, world_size, scale_fmt)?;

        Ok(Self {
            dim: args.dim,
            n_routed_experts: args.n_routed_experts,
            n_activated_experts: args.n_activated_experts,
            gate: Gate::new(args, device)?,
            experts,
            shared_experts,
        })
    }

    pub fn forward(&self, x: &Tensor, cfg: &RuntimeConfig) -> Result<Tensor> {
        let shape = x.dims().to_vec();
        let total_tokens: usize = shape.iter().take(shape.len() - 1).product();
        let x_flat = x.reshape((total_tokens, self.dim))?;
        let (weights, indices) = self.gate.forward(&x_flat)?;

        let mut y = Tensor::zeros_like(&x_flat)?;
        let batch_size = x_flat.dims()[0];

        let indices_data: Vec<u32> = indices.flatten_all()?.to_vec1()?;
        let weights_data: Vec<f32> = weights.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;

        for expert_idx in 0..self.n_routed_experts {
            let expert = match &self.experts[expert_idx] {
                Some(e) => e,
                None => continue,
            };

            let mut token_indices: Vec<u32> = Vec::new();
            let mut token_weights: Vec<f32> = Vec::new();

            for token_id in 0..batch_size {
                for k in 0..self.n_activated_experts {
                    let flat_idx = token_id * self.n_activated_experts + k;
                    if indices_data[flat_idx] == expert_idx as u32 {
                        token_indices.push(token_id as u32);
                        token_weights.push(weights_data[flat_idx]);
                    }
                }
            }

            if token_indices.is_empty() {
                continue;
            }

            let device = x.device();
            let idx_tensor = Tensor::new(token_indices.as_slice(), device)?;
            let w_tensor = Tensor::new(token_weights.as_slice(), device)?
                .to_dtype(x.dtype())?
                .unsqueeze(1)?;

            let x_expert = x_flat.index_select(&idx_tensor, 0)?;
            let expert_out = expert.forward(&x_expert, cfg.gemm_impl)?;
            let weighted_out = expert_out.broadcast_mul(&w_tensor)?;

            y = scatter_add_1d(&y, &idx_tensor, &weighted_out)?;
        }

        // All-reduce routed expert output across ranks (Python model.py:691-692)
        cfg.dist.all_reduce(&mut y)?;

        // Shared experts run on full input, then combine
        let z = self.shared_experts.forward(&x_flat, cfg)?;
        (y + z)?.reshape(shape)
    }
}

// ---------------------------------------------------------------------------
// FFN (MLP or MoE)
// ---------------------------------------------------------------------------

pub enum FFN {
    Dense(MLP),
    MoE(MoE),
}

impl FFN {
    pub fn forward(&self, x: &Tensor, cfg: &RuntimeConfig) -> Result<Tensor> {
        match self {
            FFN::Dense(mlp) => mlp.forward(x, cfg),
            FFN::MoE(moe) => moe.forward(x, cfg),
        }
    }
}

// ---------------------------------------------------------------------------
// Transformer Block
// ---------------------------------------------------------------------------

pub struct Block {
    pub attn: MLA,
    pub ffn: FFN,
    pub attn_norm: RMSNorm,
    pub ffn_norm: RMSNorm,
}

impl Block {
    pub fn new(layer_id: usize, args: &ModelArgs, device: &Device, world_size: usize, rank: usize, attn_impl: AttnImpl) -> Result<Self> {
        let weight_dtype = args.weight_dtype();
        let scale_fmt = args.scale_fmt.clone();
        let attn = MLA::new(args, device, world_size, attn_impl)?;
        let ffn = if layer_id < args.n_dense_layers {
            FFN::Dense(MLP::new(args.dim, args.inter_dim, weight_dtype, device, world_size, scale_fmt)?)
        } else {
            FFN::MoE(MoE::new(args, device, world_size, rank)?)
        };
        let attn_norm = RMSNorm::new(args.dim, 1e-6, device)?;
        let ffn_norm = RMSNorm::new(args.dim, 1e-6, device)?;
        Ok(Self { attn, ffn, attn_norm, ffn_norm })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self, x: &Tensor, start_pos: usize, cos: &Tensor, sin: &Tensor,
        mask: Option<&Tensor>, cache: &mut MLACache, cfg: &RuntimeConfig,
    ) -> Result<Tensor> {
        let residual = x.clone();
        let h = self.attn.forward(&self.attn_norm.forward(x)?, start_pos, cos, sin, mask, cache, cfg)?;
        let x = (residual + h)?;

        let residual = x.clone();
        let h = self.ffn.forward(&self.ffn_norm.forward(&x)?, cfg)?;
        residual + h
    }
}

// ---------------------------------------------------------------------------
// Transformer
// ---------------------------------------------------------------------------

pub struct TransformerCache {
    pub layers: Vec<MLACache>,
}

pub struct Transformer {
    pub max_seq_len: usize,
    pub embed: ParallelEmbedding,
    pub layers: Vec<Block>,
    pub norm: RMSNorm,
    pub head: ColumnParallelLinear,
    pub rotary: RotaryEmbedding,
    pub args: ModelArgs,
}

impl Transformer {
    pub fn new(args: &ModelArgs, device: &Device, dist: &DistributedContext, attn_impl: AttnImpl) -> Result<Self> {
        let world_size = dist.world_size;
        let rank = dist.rank;
        let scale_fmt = args.scale_fmt.clone();
        let embed = ParallelEmbedding::new(args.vocab_size, args.dim, world_size, rank, device)?;
        let mut layers = Vec::with_capacity(args.n_layers);
        for layer_id in 0..args.n_layers {
            layers.push(Block::new(layer_id, args, device, world_size, rank, attn_impl)?);
        }
        let norm = RMSNorm::new(args.dim, 1e-6, device)?;
        let head = ColumnParallelLinear::new(args.dim, args.vocab_size, false, DType::BF16, device, world_size, scale_fmt)?;
        let rotary = precompute_freqs(args, device)?;

        Ok(Self { max_seq_len: args.max_seq_len, embed, layers, norm, head, rotary, args: args.clone() })
    }

    pub fn new_cache(&self, device: &Device, attn_impl: AttnImpl) -> Result<TransformerCache> {
        let world_size = 1; // Cache dimensions use n_local_heads which already accounts for world_size
        let n_local_heads = self.args.n_heads / world_size.max(1);
        let mut layers = Vec::with_capacity(self.args.n_layers);
        for _ in 0..self.args.n_layers {
            match attn_impl {
                AttnImpl::Absorb => {
                    layers.push(MLACache::new_absorb(
                        self.args.max_batch_size, self.args.max_seq_len,
                        self.args.kv_lora_rank, self.args.qk_rope_head_dim, device,
                    )?);
                }
                AttnImpl::Naive => {
                    layers.push(MLACache::new_naive(
                        self.args.max_batch_size, self.args.max_seq_len,
                        n_local_heads, self.args.qk_head_dim(), self.args.v_head_dim, device,
                    )?);
                }
            }
        }
        Ok(TransformerCache { layers })
    }

    pub fn forward(&self, tokens: &Tensor, start_pos: usize, cache: &mut TransformerCache, cfg: &RuntimeConfig) -> Result<Tensor> {
        let (_, seqlen) = tokens.dims2()?;
        let mut h = self.embed.forward(tokens, cfg.dist)?;

        let cos = self.rotary.cos.narrow(0, start_pos, seqlen)?;
        let sin = self.rotary.sin.narrow(0, start_pos, seqlen)?;

        let mask = if seqlen > 1 {
            Some(create_causal_mask(seqlen, tokens.device())?)
        } else {
            None
        };

        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, start_pos, &cos, &sin, mask.as_ref(), &mut cache.layers[i], cfg)?;
        }

        let h = self.norm.forward(&h)?;
        let h = h.narrow(1, seqlen - 1, 1)?.squeeze(1)?;
        let logits = self.head.forward(&h, cfg.gemm_impl)?;

        // All-gather logits across ranks (Python model.py:793-798)
        cfg.dist.all_gather_cat_last(&logits)
    }

    /// Load weights from a safetensors file.
    pub fn load_safetensors(&mut self, path: &str) -> Result<()> {
        let data = std::fs::read(path)
            .map_err(|e| candle_core::Error::Msg(format!("IO error: {e}")))?;
        let tensors = safetensors::SafeTensors::deserialize(&data)
            .map_err(|e| candle_core::Error::Msg(format!("safetensors error: {e}")))?;

        let device = self.embed.weight.device().clone();
        let mut loaded: HashMap<String, Tensor> = HashMap::new();
        for (name, view) in tensors.tensors() {
            let dtype = safetensors_dtype_to_candle(view.dtype());
            let shape: Vec<usize> = view.shape().to_vec();
            let tensor = Tensor::from_raw_buffer(view.data(), dtype, &shape, &device)?;
            loaded.insert(name.to_string(), tensor);
        }

        if let Some(t) = loaded.get("embed.weight") {
            self.embed.weight = t.to_dtype(DType::BF16)?;
        }
        for layer_id in 0..self.args.n_layers {
            let prefix = format!("layers.{layer_id}");
            self.load_layer_weights(&loaded, &prefix, layer_id)?;
        }
        if let Some(t) = loaded.get("norm.weight") {
            self.norm.weight = t.to_dtype(DType::BF16)?;
        }
        if let Some(t) = loaded.get("head.weight") {
            self.head.inner.weight = t.to_dtype(DType::BF16)?;
        }
        Ok(())
    }

    fn load_layer_weights(&mut self, loaded: &HashMap<String, Tensor>, prefix: &str, layer_id: usize) -> Result<()> {
        let layer = &mut self.layers[layer_id];

        load_weight(&mut layer.attn_norm.weight, loaded, &format!("{prefix}.attn_norm.weight"))?;
        load_weight(&mut layer.ffn_norm.weight, loaded, &format!("{prefix}.ffn_norm.weight"))?;

        let attn = &mut layer.attn;
        if attn.q_lora_rank == 0 {
            if let Some(wq) = attn.wq.as_mut() {
                load_linear_weights(&mut wq.inner, loaded, &format!("{prefix}.attn.wq"))?;
            }
        } else {
            if let Some(w) = attn.wq_a.as_mut() { load_linear_weights(w, loaded, &format!("{prefix}.attn.wq_a"))?; }
            if let Some(n) = attn.q_norm.as_mut() { load_weight(&mut n.weight, loaded, &format!("{prefix}.attn.q_norm.weight"))?; }
            if let Some(w) = attn.wq_b.as_mut() { load_linear_weights(&mut w.inner, loaded, &format!("{prefix}.attn.wq_b"))?; }
        }
        load_linear_weights(&mut attn.wkv_a, loaded, &format!("{prefix}.attn.wkv_a"))?;
        load_weight(&mut attn.kv_norm.weight, loaded, &format!("{prefix}.attn.kv_norm.weight"))?;
        load_linear_weights(&mut attn.wkv_b.inner, loaded, &format!("{prefix}.attn.wkv_b"))?;
        load_linear_weights(&mut attn.wo.inner, loaded, &format!("{prefix}.attn.wo"))?;

        match &mut layer.ffn {
            FFN::Dense(mlp) => {
                load_linear_weights(&mut mlp.w1.inner, loaded, &format!("{prefix}.ffn.w1"))?;
                load_linear_weights(&mut mlp.w2.inner, loaded, &format!("{prefix}.ffn.w2"))?;
                load_linear_weights(&mut mlp.w3.inner, loaded, &format!("{prefix}.ffn.w3"))?;
            }
            FFN::MoE(moe) => {
                if let Some(t) = loaded.get(&format!("{prefix}.ffn.gate.weight")) {
                    moe.gate.weight = t.to_dtype(DType::BF16)?;
                }
                if let Some(t) = loaded.get(&format!("{prefix}.ffn.gate.bias")) {
                    moe.gate.bias = Some(t.to_dtype(DType::F32)?);
                }
                load_linear_weights(&mut moe.shared_experts.w1.inner, loaded, &format!("{prefix}.ffn.shared_experts.w1"))?;
                load_linear_weights(&mut moe.shared_experts.w2.inner, loaded, &format!("{prefix}.ffn.shared_experts.w2"))?;
                load_linear_weights(&mut moe.shared_experts.w3.inner, loaded, &format!("{prefix}.ffn.shared_experts.w3"))?;
                for i in 0..moe.n_routed_experts {
                    if let Some(expert) = &mut moe.experts[i] {
                        load_linear_weights(&mut expert.w1, loaded, &format!("{prefix}.ffn.experts.{i}.w1"))?;
                        load_linear_weights(&mut expert.w2, loaded, &format!("{prefix}.ffn.experts.{i}.w2"))?;
                        load_linear_weights(&mut expert.w3, loaded, &format!("{prefix}.ffn.experts.{i}.w3"))?;
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Utility functions
// ---------------------------------------------------------------------------

fn load_weight(target: &mut Tensor, loaded: &HashMap<String, Tensor>, key: &str) -> Result<()> {
    if let Some(t) = loaded.get(key) {
        *target = t.to_dtype(target.dtype())?;
    }
    Ok(())
}

fn load_linear_weights(lin: &mut Linear, loaded: &HashMap<String, Tensor>, prefix: &str) -> Result<()> {
    if let Some(t) = loaded.get(&format!("{prefix}.weight")) {
        lin.weight = t.clone();
    }
    if let Some(t) = loaded.get(&format!("{prefix}.scale")) {
        lin.scale = Some(t.to_dtype(DType::F32)?);
    }
    if let Some(t) = loaded.get(&format!("{prefix}.bias")) {
        lin.bias = Some(t.to_dtype(DType::BF16)?);
    }
    Ok(())
}

fn create_causal_mask(size: usize, device: &Device) -> Result<Tensor> {
    let mut mask_data = vec![0.0f32; size * size];
    for i in 0..size {
        for j in (i + 1)..size {
            mask_data[i * size + j] = f32::NEG_INFINITY;
        }
    }
    Tensor::from_vec(mask_data, (size, size), device)
}

/// Top-k on last dimension (CPU fallback for small tensors like gate scores).
fn topk_last_dim(input: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    let device = input.device();
    let dims = input.dims().to_vec();
    let last_dim = dims[dims.len() - 1];
    let leading: usize = dims.iter().take(dims.len() - 1).product();

    let input_f32: Vec<f32> = input.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;

    let mut values_out = Vec::with_capacity(leading * k);
    let mut indices_out = Vec::with_capacity(leading * k);

    for row in 0..leading {
        let offset = row * last_dim;
        let mut sorted: Vec<(f32, usize)> = (0..last_dim)
            .map(|j| (input_f32[offset + j], j))
            .collect();
        sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        for i in 0..k {
            values_out.push(sorted[i].0);
            indices_out.push(sorted[i].1 as u32);
        }
    }

    let mut out_dims = dims;
    let last = out_dims.len() - 1;
    out_dims[last] = k;

    let values = Tensor::from_vec(values_out, out_dims.clone(), device)?;
    let indices = Tensor::from_vec(indices_out, out_dims, device)?;

    Ok((values, indices))
}

fn mask_non_selected_groups(
    scores: &Tensor, selected_indices: &Tensor,
    batch_size: usize, n_groups: usize,
) -> Result<Tensor> {
    let device = scores.device();
    let sel_dims = selected_indices.dims();
    let topk_groups = sel_dims[sel_dims.len() - 1];
    let score_dims = scores.dims();
    let experts_per_group = score_dims[2];

    let indices_data: Vec<u32> = selected_indices.flatten_all()?.to_vec1()?;
    let scores_data: Vec<f32> = scores.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let mut masked = scores_data;

    for b in 0..batch_size {
        let mut selected = vec![false; n_groups];
        for k in 0..topk_groups {
            selected[indices_data[b * topk_groups + k] as usize] = true;
        }
        for g in 0..n_groups {
            if !selected[g] {
                for e in 0..experts_per_group {
                    masked[b * n_groups * experts_per_group + g * experts_per_group + e] = f32::NEG_INFINITY;
                }
            }
        }
    }

    let shape: Vec<usize> = score_dims.to_vec();
    Tensor::from_vec(masked, shape, device)
}

fn gather_2d(input: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let device = input.device();
    let (batch, n) = input.dims2()?;
    let idx_dims = indices.dims();
    let k = idx_dims[idx_dims.len() - 1];

    let input_data: Vec<f32> = input.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let indices_data: Vec<u32> = indices.flatten_all()?.to_vec1()?;

    let mut result = Vec::with_capacity(batch * k);
    for i in 0..batch {
        for j in 0..k {
            let idx = indices_data[i * k + j] as usize;
            result.push(input_data[i * n + idx]);
        }
    }

    Tensor::from_vec(result, (batch, k), device)
}

fn scatter_add_1d(y: &Tensor, indices: &Tensor, src: &Tensor) -> Result<Tensor> {
    let device = y.device();
    let y_dims = y.dims().to_vec();
    let n_cols = y_dims[1];

    let mut y_data: Vec<f32> = y.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let src_data: Vec<f32> = src.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
    let idx_data: Vec<u32> = indices.flatten_all()?.to_vec1()?;

    for (i, &row) in idx_data.iter().enumerate() {
        let row = row as usize;
        for j in 0..n_cols {
            y_data[row * n_cols + j] += src_data[i * n_cols + j];
        }
    }

    Tensor::from_vec(y_data, y_dims, device)?.to_dtype(y.dtype())
}

fn safetensors_dtype_to_candle(dtype: safetensors::Dtype) -> DType {
    match dtype {
        safetensors::Dtype::F32 => DType::F32,
        safetensors::Dtype::F16 => DType::F16,
        safetensors::Dtype::BF16 => DType::BF16,
        safetensors::Dtype::U8 => DType::U8,
        safetensors::Dtype::I64 => DType::I64,
        safetensors::Dtype::U32 => DType::U32,
        safetensors::Dtype::F8_E4M3 => DType::U8,
        _ => DType::F32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::DistributedContext;

    #[test]
    fn test_rms_norm() -> Result<()> {
        let device = Device::Cpu;
        let norm = RMSNorm::new(4, 1e-6, &device)?;
        let x = Tensor::new(&[[1.0f32, 2.0, 3.0, 4.0]], &device)?.to_dtype(DType::BF16)?;
        let y = norm.forward(&x)?;
        assert_eq!(y.dims(), &[1, 4]);
        Ok(())
    }

    #[test]
    fn test_rotary_emb() -> Result<()> {
        let device = Device::Cpu;
        let args: ModelArgs = serde_json::from_str("{}").unwrap();
        let rotary = precompute_freqs(&args, &device)?;
        assert_eq!(rotary.cos.dims()[1], args.qk_rope_head_dim / 2);
        Ok(())
    }

    #[test]
    fn test_causal_mask() -> Result<()> {
        let device = Device::Cpu;
        let mask = create_causal_mask(4, &device)?;
        let data: Vec<Vec<f32>> = mask.to_vec2()?;
        assert_eq!(data[0][0], 0.0);
        assert!(data[0][1].is_infinite() && data[0][1] < 0.0);
        assert_eq!(data[1][1], 0.0);
        Ok(())
    }

    #[test]
    fn test_topk() -> Result<()> {
        let device = Device::Cpu;
        let input = Tensor::new(&[[3.0f32, 1.0, 4.0, 1.0, 5.0]], &device)?;
        let (values, indices) = topk_last_dim(&input, 3)?;
        let v: Vec<f32> = values.flatten_all()?.to_vec1()?;
        let i: Vec<u32> = indices.flatten_all()?.to_vec1()?;
        assert_eq!(v, vec![5.0, 4.0, 3.0]);
        assert_eq!(i, vec![4, 2, 0]);
        Ok(())
    }

    #[test]
    fn test_linear_f32() -> Result<()> {
        let device = Device::Cpu;
        let mut lin = Linear::new(4, 3, true, DType::F32, &device, None)?;
        lin.weight = Tensor::randn(0f32, 0.1, &[3, 4], &device)?;
        lin.bias = Some(Tensor::zeros(3, DType::F32, &device)?);
        let x = Tensor::randn(0f32, 1.0, &[2, 4], &device)?;
        let y = lin.forward(&x, GemmImpl::Bf16)?;
        assert_eq!(y.dims(), &[2, 3]);
        Ok(())
    }

    #[test]
    fn test_row_parallel_linear() -> Result<()> {
        let device = Device::Cpu;
        let dist = DistributedContext::single();
        let cfg = RuntimeConfig {
            gemm_impl: GemmImpl::Bf16,
            attn_impl: AttnImpl::Absorb,
            dist: &dist,
        };
        let mut rpl = RowParallelLinear::new(8, 4, true, DType::F32, &device, 1, None)?;
        rpl.inner.weight = Tensor::randn(0f32, 0.1, &[4, 8], &device)?;
        rpl.inner.bias = Some(Tensor::zeros(4, DType::F32, &device)?);
        let x = Tensor::randn(0f32, 1.0, &[2, 8], &device)?;
        let y = rpl.forward(&x, &cfg)?;
        assert_eq!(y.dims(), &[2, 4]);
        Ok(())
    }

    #[test]
    fn test_parallel_embedding() -> Result<()> {
        let device = Device::Cpu;
        let dist = DistributedContext::single();
        let emb = ParallelEmbedding::new(100, 16, 1, 0, &device)?;
        let tokens = Tensor::new(&[[1i64, 2, 3]], &device)?;
        let out = emb.forward(&tokens, &dist)?;
        assert_eq!(out.dims(), &[1, 3, 16]);
        Ok(())
    }
}
