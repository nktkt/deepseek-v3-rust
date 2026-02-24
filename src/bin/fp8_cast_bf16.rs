//! FP8 to BF16 weight conversion tool.
//!
//! Reads FP8-quantized HuggingFace model weights and converts them to BF16 format.
//! Equivalent to the original `fp8_cast_bf16.py`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use serde_json::Value;

use deepseek_v3::kernel::weight_dequant;

#[derive(Parser, Debug)]
#[command(name = "fp8-cast-bf16")]
#[command(about = "Convert FP8 weights to BF16 format")]
struct Args {
    /// Path to the FP8 HuggingFace model directory
    #[arg(long)]
    input_fp8_hf_path: String,

    /// Path to save the BF16 model
    #[arg(long)]
    output_bf16_hf_path: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let device = Device::Cpu;

    let fp8_path = Path::new(&args.input_fp8_hf_path);
    let bf16_path = Path::new(&args.output_bf16_hf_path);
    std::fs::create_dir_all(bf16_path)?;

    // Load model index
    let index_path = fp8_path.join("model.safetensors.index.json");
    let index_str = std::fs::read_to_string(&index_path)
        .context("Failed to read model.safetensors.index.json")?;
    let mut model_index: Value = serde_json::from_str(&index_str)?;

    let weight_map: HashMap<String, String> = {
        let wm = model_index["weight_map"].as_object()
            .context("weight_map not found in index")?;
        wm.iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect()
    };

    // Cache for loaded files
    let mut loaded_files: HashMap<String, HashMap<String, Tensor>> = HashMap::new();
    let mut fp8_weight_names: Vec<String> = Vec::new();

    // Get tensor from cache or load from disk
    fn get_tensor<'a>(
        name: &str,
        weight_map: &HashMap<String, String>,
        loaded_files: &'a mut HashMap<String, HashMap<String, Tensor>>,
        fp8_path: &Path,
        device: &Device,
    ) -> Result<Tensor> {
        let file_name = weight_map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor {name} not found in weight_map"))?;
        if !loaded_files.contains_key(file_name) {
            let file_path = fp8_path.join(file_name);
            let data = std::fs::read(&file_path)?;
            let tensors = safetensors::SafeTensors::deserialize(&data)
                .map_err(|e| anyhow::anyhow!("Deserialize error: {e}"))?;
            let mut tensor_map = HashMap::new();
            for (tname, view) in tensors.tensors() {
                let dtype = safetensors_dtype(view.dtype());
                let shape: Vec<usize> = view.shape().to_vec();
                let tensor = Tensor::from_raw_buffer(view.data(), dtype, &shape, device)?;
                tensor_map.insert(tname.to_string(), tensor);
            }
            loaded_files.insert(file_name.clone(), tensor_map);
        }
        loaded_files[file_name]
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Tensor {name} not found in file {file_name}"))
    }

    // Collect all safetensors files
    let mut safetensor_files: Vec<String> = Vec::new();
    for entry in std::fs::read_dir(fp8_path)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_string();
        if name.ends_with(".safetensors") {
            safetensor_files.push(name);
        }
    }
    safetensor_files.sort();

    let pb = ProgressBar::new(safetensor_files.len() as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("[{elapsed_precise}] {bar:40} {pos}/{len} {msg}")
            .unwrap(),
    );

    for file_name in &safetensor_files {
        let file_path = fp8_path.join(file_name);
        let data = std::fs::read(&file_path)?;
        let tensors = safetensors::SafeTensors::deserialize(&data)
            .map_err(|e| anyhow::anyhow!("Deserialize error: {e}"))?;

        let mut current_tensors: HashMap<String, Tensor> = HashMap::new();
        for (name, view) in tensors.tensors() {
            let dtype = safetensors_dtype(view.dtype());
            let shape: Vec<usize> = view.shape().to_vec();
            let tensor = Tensor::from_raw_buffer(view.data(), dtype, &shape, &device)?;
            current_tensors.insert(name.to_string(), tensor);
        }
        loaded_files.insert(file_name.clone(), current_tensors.clone());

        let mut new_state_dict: Vec<(String, Vec<u8>, Vec<usize>, safetensors::Dtype)> = Vec::new();

        for (weight_name, weight) in &current_tensors {
            if weight_name.ends_with("_scale_inv") {
                continue;
            }

            if weight.dtype() == DType::U8 {
                // FP8 weight - dequantize
                let scale_inv_name = format!("{weight_name}_scale_inv");
                match get_tensor(&scale_inv_name, &weight_map, &mut loaded_files, fp8_path, &device) {
                    Ok(scale_inv) => {
                        fp8_weight_names.push(weight_name.clone());
                        let dequantized = weight_dequant(weight, &scale_inv, 128)?;
                        let bf16_data = tensor_to_bytes(&dequantized)?;
                        new_state_dict.push((
                            weight_name.clone(),
                            bf16_data,
                            dequantized.dims().to_vec(),
                            safetensors::Dtype::BF16,
                        ));
                    }
                    Err(_) => {
                        eprintln!("Warning: Missing scale_inv tensor for {weight_name}, skipping conversion");
                        let data = tensor_to_bytes(weight)?;
                        new_state_dict.push((
                            weight_name.clone(),
                            data,
                            weight.dims().to_vec(),
                            safetensors::Dtype::U8,
                        ));
                    }
                }
            } else {
                let dtype_st = candle_dtype_to_safetensors(weight.dtype());
                let data = tensor_to_bytes(weight)?;
                new_state_dict.push((
                    weight_name.clone(),
                    data,
                    weight.dims().to_vec(),
                    dtype_st,
                ));
            }
        }

        // Save new file
        let mut tensor_views: HashMap<String, safetensors::tensor::TensorView<'_>> = HashMap::new();
        for (name, data, shape, dtype) in &new_state_dict {
            let view = safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)
                .map_err(|e| anyhow::anyhow!("TensorView error: {e}"))?;
            tensor_views.insert(name.clone(), view);
        }

        let serialized = safetensors::tensor::serialize(&tensor_views, &None)
            .map_err(|e| anyhow::anyhow!("Serialize error: {e}"))?;
        let save_path = bf16_path.join(file_name);
        std::fs::write(save_path, serialized)?;

        // Memory management: keep only 2 most recent files
        if loaded_files.len() > 2 {
            let oldest = loaded_files.keys().next().cloned();
            if let Some(key) = oldest {
                loaded_files.remove(&key);
            }
        }

        pb.inc(1);
    }
    pb.finish_with_message("Conversion done");

    // Update model index - remove scale_inv entries
    if let Some(wm) = model_index.get_mut("weight_map").and_then(|v| v.as_object_mut()) {
        for weight_name in &fp8_weight_names {
            let scale_inv_name = format!("{weight_name}_scale_inv");
            wm.remove(&scale_inv_name);
        }
    }

    let new_index_path = bf16_path.join("model.safetensors.index.json");
    let new_index_str = serde_json::to_string_pretty(&model_index)?;
    std::fs::write(new_index_path, new_index_str)?;

    println!("FP8 to BF16 conversion complete!");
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
        _ => Err(anyhow::anyhow!("Unsupported dtype: {:?}", tensor.dtype())),
    }
}
