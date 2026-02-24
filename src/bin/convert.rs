//! Checkpoint conversion tool.
//!
//! Converts HuggingFace format model checkpoints to the DeepSeek-V3 inference format,
//! with optional model parallelism sharding.
//!
//! Equivalent to the original `convert.py`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};

#[derive(Parser, Debug)]
#[command(name = "deepseek-v3-convert")]
#[command(about = "Convert HuggingFace checkpoints to DeepSeek-V3 inference format")]
struct Args {
    /// Path to the HuggingFace checkpoint directory
    #[arg(long)]
    hf_ckpt_path: String,

    /// Path to save the converted checkpoint
    #[arg(long)]
    save_path: String,

    /// Total number of routed experts
    #[arg(long)]
    n_experts: usize,

    /// Model parallelism factor
    #[arg(long)]
    model_parallel: usize,
}

/// Weight name mapping from HuggingFace to DeepSeek-V3 format.
fn get_mapping() -> HashMap<&'static str, (&'static str, Option<usize>)> {
    let mut m = HashMap::new();
    m.insert("embed_tokens", ("embed", Some(0)));
    m.insert("input_layernorm", ("attn_norm", None));
    m.insert("post_attention_layernorm", ("ffn_norm", None));
    m.insert("q_proj", ("wq", Some(0)));
    m.insert("q_a_proj", ("wq_a", None));
    m.insert("q_a_layernorm", ("q_norm", None));
    m.insert("q_b_proj", ("wq_b", Some(0)));
    m.insert("kv_a_proj_with_mqa", ("wkv_a", None));
    m.insert("kv_a_layernorm", ("kv_norm", None));
    m.insert("kv_b_proj", ("wkv_b", Some(0)));
    m.insert("o_proj", ("wo", Some(1)));
    m.insert("gate", ("gate", None));
    m.insert("gate_proj", ("w1", Some(0)));
    m.insert("down_proj", ("w2", Some(1)));
    m.insert("up_proj", ("w3", Some(0)));
    m.insert("norm", ("norm", None));
    m.insert("lm_head", ("head", Some(0)));
    m.insert("scale", ("scale", None));
    m
}

fn main() -> Result<()> {
    let args = Args::parse();
    assert!(
        args.n_experts % args.model_parallel == 0,
        "Number of experts ({}) must be divisible by model parallelism ({})",
        args.n_experts,
        args.model_parallel
    );

    let mp = args.model_parallel;
    let n_local_experts = args.n_experts / mp;
    let mapping = get_mapping();
    let device = Device::Cpu;

    // Collect all safetensors files
    let pattern = format!("{}/*.safetensors", args.hf_ckpt_path);
    let files: Vec<String> = glob::glob(&pattern)
        .map_err(|e| anyhow::anyhow!("Glob error: {e}"))?
        .filter_map(|e| e.ok())
        .map(|p| p.to_string_lossy().to_string())
        .collect();

    println!("Found {} safetensors files", files.len());

    let mut state_dicts: Vec<HashMap<String, Tensor>> = (0..mp).map(|_| HashMap::new()).collect();

    let pb = ProgressBar::new(files.len() as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("[{elapsed_precise}] {bar:40} {pos}/{len} {msg}")
            .unwrap(),
    );

    for file_path in &files {
        let data = std::fs::read(file_path).context("Failed to read safetensors file")?;
        let tensors = safetensors::SafeTensors::deserialize(&data)
            .map_err(|e| anyhow::anyhow!("Deserialize error: {e}"))?;

        for (name, view) in tensors.tensors() {
            // Skip layer 61
            if name.contains("model.layers.61") {
                continue;
            }

            let dtype = safetensors_dtype(view.dtype());
            let shape: Vec<usize> = view.shape().to_vec();
            let param = Tensor::from_raw_buffer(view.data(), dtype, &shape, &device)?;

            // Rename
            let mut new_name = name.to_string();
            if new_name.starts_with("model.") {
                new_name = new_name["model.".len()..].to_string();
            }
            new_name = new_name.replace("self_attn", "attn");
            new_name = new_name.replace("mlp", "ffn");
            new_name = new_name.replace("weight_scale_inv", "scale");
            new_name = new_name.replace("e_score_correction_bias", "bias");

            // Find key in mapping
            let parts: Vec<&str> = new_name.split('.').collect();
            let key = if parts.len() >= 2 {
                parts[parts.len() - 2]
            } else {
                parts[0]
            };

            let (new_key, dim) = match mapping.get(key) {
                Some(&(k, d)) => (k, d),
                None => {
                    eprintln!("Warning: key '{}' not found in mapping, skipping: {}", key, name);
                    continue;
                }
            };
            new_name = new_name.replace(key, new_key);

            // Shard across model parallel ranks
            for i in 0..mp {
                let new_param = if new_name.contains("experts") && !new_name.contains("shared_experts") {
                    // Expert-level sharding: assign experts to ranks
                    let expert_parts: Vec<&str> = new_name.split('.').collect();
                    let expert_idx: Option<usize> = expert_parts.iter().enumerate().find_map(|(j, &p)| {
                        if j > 0 && expert_parts[j - 1] == "experts" {
                            p.parse().ok()
                        } else {
                            None
                        }
                    });
                    match expert_idx {
                        Some(idx) if idx < i * n_local_experts || idx >= (i + 1) * n_local_experts => {
                            continue;
                        }
                        _ => param.clone(),
                    }
                } else if let Some(d) = dim {
                    // Tensor-parallel sharding
                    let size = param.dims()[d];
                    assert!(
                        size % mp == 0,
                        "Dimension {d} of size {size} must be divisible by mp {mp}"
                    );
                    let shard_size = size / mp;
                    param.narrow(d, i * shard_size, shard_size)?.contiguous()?
                } else {
                    param.clone()
                };

                state_dicts[i].insert(new_name.clone(), new_param);
            }
        }
        pb.inc(1);
    }
    pb.finish_with_message("Done reading");

    // Save
    std::fs::create_dir_all(&args.save_path)?;
    let save_pb = ProgressBar::new(mp as u64);
    for i in 0..mp {
        let save_file = Path::new(&args.save_path).join(format!("model{i}-mp{mp}.safetensors"));
        let tensors: Vec<(&str, &Tensor)> = state_dicts[i]
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        save_safetensors(&tensors, save_file.to_str().unwrap())?;
        save_pb.inc(1);
    }
    save_pb.finish_with_message("Saved");

    // Copy tokenizer files
    let hf_path = Path::new(&args.hf_ckpt_path);
    let save_path = Path::new(&args.save_path);
    for entry in std::fs::read_dir(hf_path)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.contains("token") {
            let src = entry.path();
            let dst = save_path.join(&name);
            std::fs::copy(&src, &dst)?;
            println!("Copied {name}");
        }
    }

    println!("Conversion complete!");
    Ok(())
}

fn safetensors_dtype(dtype: safetensors::Dtype) -> DType {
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

fn candle_dtype_to_safetensors(dtype: DType) -> safetensors::Dtype {
    match dtype {
        DType::F32 => safetensors::Dtype::F32,
        DType::F16 => safetensors::Dtype::F16,
        DType::BF16 => safetensors::Dtype::BF16,
        DType::U8 => safetensors::Dtype::U8,
        DType::I64 => safetensors::Dtype::I64,
        DType::U32 => safetensors::Dtype::U32,
        _ => safetensors::Dtype::F32,
    }
}

fn save_safetensors(tensors: &[(&str, &Tensor)], path: &str) -> Result<()> {
    let mut tensor_map: HashMap<String, safetensors::tensor::TensorView<'_>> = HashMap::new();

    // We need to collect the data buffers first to ensure they live long enough
    let data_buffers: Vec<(String, Vec<u8>, Vec<usize>, safetensors::Dtype)> = tensors
        .iter()
        .map(|(name, tensor)| {
            let data = tensor_to_bytes(tensor).unwrap();
            let shape = tensor.dims().to_vec();
            let dtype = candle_dtype_to_safetensors(tensor.dtype());
            (name.to_string(), data, shape, dtype)
        })
        .collect();

    for (name, data, shape, dtype) in &data_buffers {
        let view = safetensors::tensor::TensorView::new(
            *dtype,
            shape.clone(),
            data,
        ).map_err(|e| anyhow::anyhow!("TensorView error: {e}"))?;
        tensor_map.insert(name.clone(), view);
    }

    let data = safetensors::tensor::serialize(&tensor_map, &None)
        .map_err(|e| anyhow::anyhow!("Serialize error: {e}"))?;
    std::fs::write(path, data)?;
    Ok(())
}

fn tensor_to_bytes(tensor: &Tensor) -> Result<Vec<u8>> {
    let tensor = tensor.flatten_all()?;
    match tensor.dtype() {
        DType::F32 => {
            let data: Vec<f32> = tensor.to_vec1()?;
            Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DType::BF16 => {
            let data: Vec<half::bf16> = tensor.to_vec1()?;
            Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DType::F16 => {
            let data: Vec<half::f16> = tensor.to_vec1()?;
            Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DType::U8 => {
            let data: Vec<u8> = tensor.to_vec1()?;
            Ok(data)
        }
        DType::U32 => {
            let data: Vec<u32> = tensor.to_vec1()?;
            Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        DType::I64 => {
            let data: Vec<i64> = tensor.to_vec1()?;
            Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        _ => Err(anyhow::anyhow!("Unsupported dtype for serialization: {:?}", tensor.dtype())),
    }
}
