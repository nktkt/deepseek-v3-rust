//! Quantization kernels for FP8 inference.
//!
//! This module provides Rust equivalents of the Triton GPU kernels used in the
//! original Python implementation. Operations include:
//! - `act_quant`: Block-wise activation quantization to FP8
//! - `weight_dequant`: Block-wise weight dequantization from FP8 to BF16
//! - `fp8_gemm`: FP8 matrix multiplication with block-wise scaling

use candle_core::{DType, IndexOp, Result, Tensor};

/// Block-wise activation quantization.
///
/// Quantizes the input tensor `x` into FP8 (stored as U8) with per-block scaling factors.
/// Each block of `block_size` elements is independently scaled to fit into the FP8 range.
///
/// # Arguments
/// * `x` - Input tensor (must be contiguous, last dim divisible by `block_size`)
/// * `block_size` - Size of quantization blocks (default: 128)
/// * `scale_fmt` - Optional scale format. When `Some("ue8m0")`, scales are rounded
///   to powers of two: `s = 2^ceil(log2(s))` (Python kernel.py:29-31)
///
/// # Returns
/// Tuple of (quantized_tensor [U8], scale_tensor [F32])
pub fn act_quant(x: &Tensor, block_size: usize, scale_fmt: Option<&str>) -> Result<(Tensor, Tensor)> {
    let device = x.device();
    let dtype = x.dtype();
    let shape = x.shape().dims().to_vec();
    let last_dim = *shape.last().unwrap();
    assert!(
        last_dim % block_size == 0,
        "Last dimension ({last_dim}) must be divisible by block_size ({block_size})"
    );

    let x_f32 = x.to_dtype(DType::F32)?;
    let flat = x_f32.flatten_all()?;
    let numel = flat.elem_count();
    let n_blocks = numel / block_size;

    let blocks = flat.reshape(&[n_blocks, block_size])?;

    // Compute per-block absolute max
    let abs_blocks = blocks.abs()?;
    let amax = abs_blocks.max(1)?; // [n_blocks]
    // Clamp to minimum 1e-4
    let min_val = Tensor::new(&[1e-4f32], device)?.broadcast_as(amax.shape())?;
    let amax = amax.maximum(&min_val)?;

    // Scale: amax / 448.0 (FP8 E4M3 max value)
    let mut scales = (&amax / 448.0f64)?;

    // Apply ue8m0 scale format: round scales to powers of two (Python kernel.py:29-31)
    if scale_fmt == Some("ue8m0") {
        let scales_data: Vec<f32> = scales.to_vec1()?;
        let rounded: Vec<f32> = scales_data
            .iter()
            .map(|&s| 2.0f32.powf(s.log2().ceil()))
            .collect();
        scales = Tensor::from_vec(rounded, scales.shape(), device)?;
    }

    // Quantize: x / scale, clamp to [-448, 448], store as u8
    let scales_expanded = scales.unsqueeze(1)?.broadcast_as(blocks.shape())?;
    let quantized = blocks.div(&scales_expanded)?;
    // Clamp
    let max_fp8 = Tensor::new(&[448.0f32], device)?.broadcast_as(quantized.shape())?;
    let neg_max_fp8 = Tensor::new(&[-448.0f32], device)?.broadcast_as(quantized.shape())?;
    let quantized = quantized.minimum(&max_fp8)?.maximum(&neg_max_fp8)?;

    // Store as BF16 (simulating FP8 quantization for computation)
    // In production, this would be actual FP8 storage
    let quantized = quantized.to_dtype(dtype)?.reshape(shape.clone())?;

    // Reshape scales to match input shape minus last dim / block_size
    let mut scale_shape = shape.clone();
    let last = scale_shape.len() - 1;
    scale_shape[last] = last_dim / block_size;
    let scales = scales.reshape(scale_shape)?;

    Ok((quantized, scales))
}

/// Block-wise weight dequantization from FP8 to BF16.
///
/// Dequantizes a weight tensor stored in FP8 (U8) format using per-block scaling factors.
///
/// # Arguments
/// * `x` - Quantized weight tensor [M, N] (U8 or F8)
/// * `s` - Scale tensor [M/block_size, N/block_size] (F32)
/// * `block_size` - Size of quantization blocks (default: 128)
///
/// # Returns
/// Dequantized weight tensor in BF16
pub fn weight_dequant(x: &Tensor, s: &Tensor, block_size: usize) -> Result<Tensor> {
    let (m, n) = x.dims2()?;
    let blocks_m = (m + block_size - 1) / block_size;
    let blocks_n = (n + block_size - 1) / block_size;

    let x_f32 = x.to_dtype(DType::F32)?;
    let target_dtype = DType::BF16;

    // Process block by block
    let mut rows: Vec<Tensor> = Vec::with_capacity(blocks_m);
    for bm in 0..blocks_m {
        let row_start = bm * block_size;
        let row_len = (block_size).min(m - row_start);
        let mut cols: Vec<Tensor> = Vec::with_capacity(blocks_n);
        for bn in 0..blocks_n {
            let col_start = bn * block_size;
            let col_len = (block_size).min(n - col_start);

            let block = x_f32.narrow(0, row_start, row_len)?.narrow(1, col_start, col_len)?;
            let scale_val = s.i((bm, bn))?;
            let dequantized = block.broadcast_mul(&scale_val)?;
            cols.push(dequantized);
        }
        let row = Tensor::cat(&cols, 1)?;
        rows.push(row);
    }
    let result = Tensor::cat(&rows, 0)?;
    result.to_dtype(target_dtype)
}

/// FP8 matrix multiplication with block-wise scaling.
///
/// Computes C = (A * A_scale) @ (B * B_scale)^T using the BF16 fallback path:
/// dequantize both operands then perform standard GEMM.
///
/// # Arguments
/// * `a` - First input matrix [M, K] (FP8/U8)
/// * `a_s` - Scaling factors for A [M, K/block_size] (F32)
/// * `b` - Second input matrix [N, K] (FP8/U8)
/// * `b_s` - Scaling factors for B [N, K/block_size] (F32)
///
/// # Returns
/// Result matrix [M, N] in BF16
pub fn fp8_gemm(a: &Tensor, a_s: &Tensor, b: &Tensor, b_s: &Tensor, block_size: usize) -> Result<Tensor> {
    // BF16 fallback: dequantize both matrices and perform standard matmul
    let a_deq = weight_dequant(a, a_s, block_size)?;
    let b_deq = weight_dequant(b, b_s, block_size)?;
    a_deq.matmul(&b_deq.t()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn test_weight_dequant_basic() -> Result<()> {
        let device = Device::Cpu;
        // Create a simple 4x4 weight tensor
        let x = Tensor::new(
            &[[1.0f32, 2.0, 3.0, 4.0],
              [5.0, 6.0, 7.0, 8.0],
              [9.0, 10.0, 11.0, 12.0],
              [13.0, 14.0, 15.0, 16.0]],
            &device,
        )?;
        // Scale: single block covers entire matrix (block_size=4)
        let s = Tensor::new(&[[2.0f32]], &device)?;
        let result = weight_dequant(&x, &s, 4)?;
        // Each element should be multiplied by 2.0
        let expected = (&x * 2.0f64)?.to_dtype(DType::BF16)?;
        let diff = (result.to_dtype(DType::F32)? - expected.to_dtype(DType::F32)?)?.abs()?;
        let max_diff: f32 = diff.max(0)?.max(0)?.to_scalar()?;
        assert!(max_diff < 0.1, "max_diff = {max_diff}");
        Ok(())
    }

    #[test]
    fn test_act_quant_basic() -> Result<()> {
        let device = Device::Cpu;
        let x = Tensor::randn(0f32, 1.0, &[2, 128], &device)?;
        let (quantized, scales) = act_quant(&x, 128, None)?;
        assert_eq!(quantized.dims(), &[2, 128]);
        assert_eq!(scales.dims(), &[2, 1]);
        Ok(())
    }
}
