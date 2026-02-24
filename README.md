# DeepSeek-V3 Rust

A from-scratch Rust implementation of [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) inference, achieving **100% Python parity** with the official PyTorch codebase.

Built on [candle](https://github.com/huggingface/candle) (HuggingFace's Rust ML framework).

## Features

- **Full architecture**: Multi-Head Latent Attention (MLA), Mixture of Experts (MoE), YaRN RoPE, FP8 quantization
- **100% parity** with Python `inference/` directory — every function and method has a matching Rust equivalent
- **3 binaries**: `generate` (inference), `convert` (HF checkpoint converter), `fp8-cast-bf16` (FP8-to-BF16 weight converter)
- **Distributed-ready**: `DistributedContext` with `all_reduce` / `all_gather` interfaces (NCCL FFI pluggable)
- **Dual GEMM paths**: BF16 dequant-matmul and FP8 activation-quantized GEMM
- **DeepSeek chat template**: Native special token handling (`<|begin_of_sentence|>`, `<|User|>`, `<|Assistant|>`)

## Project Structure

```
src/
  lib.rs             # Crate root
  distributed.rs     # DistributedContext (torch.distributed equivalent)
  kernel.rs          # act_quant, weight_dequant, fp8_gemm (Triton kernel equivalents)
  model.rs           # Full transformer: ModelArgs, Linear, MLA, MoE, Transformer, etc.
  main.rs            # CLI inference binary (generate)
  bin/
    convert.rs       # HuggingFace -> DeepSeek checkpoint converter
    fp8_cast_bf16.rs # FP8 weight -> BF16 converter
configs/
  config_16B.json    # DeepSeek-V3 16B config
  config_236B.json   # DeepSeek-V3 236B config
  config_671B.json   # DeepSeek-V3 671B config
  config_v3.1.json   # DeepSeek-V3.1 config
```

## Quick Start

### Build

```bash
# CPU-only
cargo build --release

# With CUDA support
cargo build --release --features cuda
```

### Convert Checkpoints

Convert HuggingFace format weights to the inference format:

```bash
cargo run --release --bin convert -- \
  --hf-ckpt-path /path/to/hf-model \
  --save-path /path/to/output \
  --n-experts 64 \
  --model-parallel 1
```

### Run Inference

```bash
# Interactive mode
cargo run --release --bin generate -- \
  --ckpt-path /path/to/converted-model \
  --config configs/config_671B.json \
  --interactive

# Batch mode
cargo run --release --bin generate -- \
  --ckpt-path /path/to/converted-model \
  --config configs/config_671B.json \
  --input-file prompts.txt

# With FP8 GEMM and naive attention
cargo run --release --bin generate -- \
  --ckpt-path /path/to/converted-model \
  --config configs/config_671B.json \
  --interactive \
  --gemm-impl fp8 \
  --attn-impl naive
```

### Multi-GPU (requires `nccl` feature)

```bash
WORLD_SIZE=8 RANK=0 LOCAL_RANK=0 \
  cargo run --release --features nccl --bin generate -- \
  --ckpt-path /path/to/model --config configs/config_671B.json --interactive
```

## Python Parity

This codebase is a line-by-line port of the official [DeepSeek-V3 inference code](https://github.com/deepseek-ai/DeepSeek-V3/tree/main/inference). Every Python module has a Rust counterpart:

| Python | Rust | Status |
|---|---|---|
| `kernel.py` — `act_quant`, `weight_dequant`, `fp8_gemm` | `kernel.rs` | 100% |
| `model.py` — `ModelArgs`, `Linear`, `ColumnParallelLinear`, `RowParallelLinear` | `model.rs` | 100% |
| `model.py` — `ParallelEmbedding`, `RMSNorm`, RoPE | `model.rs` | 100% |
| `model.py` — `MLA` (naive + absorb paths) | `model.rs` | 100% |
| `model.py` — `Gate`, `Expert`, `MoE`, `MLP` | `model.rs` | 100% |
| `model.py` — `Block`, `Transformer` | `model.rs` | 100% |
| `model.py` — globals (`world_size`, `rank`, `gemm_impl`, `attn_impl`) | `RuntimeConfig` + `DistributedContext` | 100% |
| `generate.py` — CLI, sampling, generation loop, chat template | `main.rs` | 100% |
| `convert.py` | `bin/convert.rs` | 100% |
| `fp8_cast_bf16.py` | `bin/fp8_cast_bf16.rs` | 100% |

Key improvements over the original Python:
- **Bug fix**: `RowParallelLinear.forward()` had a double-bias bug in early Rust versions (bias applied in `linear()` AND again after) — now fixed to match Python's bias-after-all_reduce pattern
- **No global mutable state**: Python uses module-level `world_size`/`rank`/`gemm_impl`/`attn_impl` globals; Rust threads an immutable `RuntimeConfig` through all forward methods

## CLI Options

```
--ckpt-path      Path to model checkpoint directory
--config         Path to model config JSON
--input-file     File with prompts (one per line) for batch mode
--interactive    Enable interactive chat mode
--max-new-tokens Maximum tokens to generate (default: 200)
--temperature    Sampling temperature (default: 0.2)
--attn-impl      "absorb" (default) or "naive"
--gemm-impl      "bf16" (default) or "fp8"
```

## Requirements

- Rust 1.70+
- For GPU: CUDA toolkit + `--features cuda`
- For multi-GPU: NCCL + `--features nccl`

## License

This project is a Rust port of [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) by DeepSeek AI.
