//! DeepSeek-V3 inference binary.

use std::io::{self, BufRead, Write as IoWrite};
use std::path::Path;

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, D};
use clap::Parser;
use tokenizers::Tokenizer;

use deepseek_v3::distributed::DistributedContext;
use deepseek_v3::model::{AttnImpl, GemmImpl, ModelArgs, RuntimeConfig, Transformer};

#[derive(Parser, Debug)]
#[command(name = "deepseek-v3-generate")]
#[command(about = "DeepSeek-V3 text generation in Rust")]
struct Args {
    /// Path to the model checkpoint directory
    #[arg(long)]
    ckpt_path: String,

    /// Path to the model configuration JSON file
    #[arg(long)]
    config: String,

    /// Path to a file containing input prompts (one per line)
    #[arg(long, default_value = "")]
    input_file: String,

    /// Enable interactive chat mode
    #[arg(long)]
    interactive: bool,

    /// Maximum number of new tokens to generate
    #[arg(long, default_value_t = 200)]
    max_new_tokens: usize,

    /// Sampling temperature (0 = greedy, >0 = stochastic)
    #[arg(long, default_value_t = 0.2)]
    temperature: f64,

    /// Attention implementation: "absorb" or "naive"
    #[arg(long, default_value = "absorb")]
    attn_impl: String,

    /// GEMM implementation: "bf16" or "fp8"
    #[arg(long, default_value = "bf16")]
    gemm_impl: String,
}

/// Sample a token from logits using temperature scaling.
fn sample(logits: &Tensor, temperature: f64) -> Result<u32> {
    if temperature <= 1e-5 {
        let token: u32 = logits.argmax(D::Minus1)?.to_scalar()?;
        return Ok(token);
    }

    let logits = (logits / temperature)?;
    let probs = candle_nn::ops::softmax(&logits.to_dtype(DType::F32)?, D::Minus1)?;

    // Gumbel-max trick for sampling
    let n = probs.elem_count();
    let uniform_data: Vec<f32> = (0..n)
        .map(|_| rand::random::<f32>().max(1e-10))
        .collect();
    let uniform = Tensor::from_vec(uniform_data, probs.shape(), probs.device())?;
    let gumbel = uniform.log()?.neg()?.log()?.neg()?;
    let perturbed = (probs.log()? + gumbel)?;
    let token: u32 = perturbed.argmax(D::Minus1)?.to_scalar()?;
    Ok(token)
}

/// Generate completion tokens from prompt tokens.
fn generate(
    model: &Transformer,
    prompt_tokens: &[Vec<u32>],
    max_new_tokens: usize,
    eos_id: u32,
    temperature: f64,
    device: &Device,
    cfg: &RuntimeConfig,
) -> Result<Vec<Vec<u32>>> {
    let batch_size = prompt_tokens.len();
    let prompt_lens: Vec<usize> = prompt_tokens.iter().map(|t| t.len()).collect();
    let max_prompt_len = *prompt_lens.iter().max().unwrap();
    assert!(
        max_prompt_len <= model.max_seq_len,
        "Prompt length ({max_prompt_len}) exceeds model max_seq_len ({})",
        model.max_seq_len
    );

    let total_len = (max_new_tokens + max_prompt_len).min(model.max_seq_len);
    let min_prompt_len = *prompt_lens.iter().min().unwrap();

    // Initialize token buffer
    let mut all_tokens: Vec<Vec<u32>> = prompt_tokens.to_vec();
    for toks in &mut all_tokens {
        toks.resize(total_len, u32::MAX);
    }

    let mut cache = model.new_cache(device, cfg.attn_impl)?;
    let mut prev_pos = 0usize;
    let mut finished = vec![false; batch_size];

    for cur_pos in min_prompt_len..total_len {
        // Build input tensor [batch, cur_pos - prev_pos]
        let mut input_data: Vec<i64> = Vec::with_capacity(batch_size * (cur_pos - prev_pos));
        for b in 0..batch_size {
            for p in prev_pos..cur_pos {
                input_data.push(all_tokens[b][p] as i64);
            }
        }
        let input = Tensor::from_vec(input_data, (batch_size, cur_pos - prev_pos), device)?;

        let logits = model.forward(&input, prev_pos, &mut cache, cfg)?;

        for b in 0..batch_size {
            if cur_pos < prompt_lens[b] {
                // Still in prompt; token already set from prompt_tokens
                continue;
            }

            if finished[b] {
                // Already finished; write eos_id to keep buffer valid for other batch elements
                all_tokens[b][cur_pos] = eos_id;
                continue;
            }

            let logit = logits.narrow(0, b, 1)?.squeeze(0)?;
            let next = if temperature > 0.0 {
                sample(&logit, temperature)?
            } else {
                logit.argmax(0)?.to_scalar::<u32>()?
            };
            all_tokens[b][cur_pos] = next;
            if next == eos_id {
                finished[b] = true;
            }
        }

        prev_pos = cur_pos;
        if finished.iter().all(|&f| f) {
            break;
        }
    }

    // Extract completions
    let mut completions = Vec::with_capacity(batch_size);
    for b in 0..batch_size {
        let start = prompt_lens[b];
        let max_end = (start + max_new_tokens).min(total_len);
        let mut comp = Vec::new();
        for i in start..max_end {
            let t = all_tokens[b][i];
            if t == eos_id || t == u32::MAX {
                break;
            }
            comp.push(t);
        }
        completions.push(comp);
    }

    Ok(completions)
}

#[derive(Debug, Clone)]
struct Message {
    role: String,
    content: String,
}

/// Apply DeepSeek-V3 chat template using special token IDs.
///
/// Format:
///   <|begin▁of▁sentence|><|User|>{content}<|Assistant|>{content}<|end▁of▁sentence|>...
///
/// Falls back to simple "User:/Assistant:" if special tokens are not found.
fn apply_chat_template(tokenizer: &Tokenizer, messages: &[Message]) -> Result<Vec<u32>> {
    // Try to look up DeepSeek special tokens
    let bos_id = tokenizer.token_to_id("<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>");
    let user_id = tokenizer.token_to_id("<\u{ff5c}User\u{ff5c}>");
    let assistant_id = tokenizer.token_to_id("<\u{ff5c}Assistant\u{ff5c}>");

    if let (Some(bos), Some(user_tok), Some(asst_tok)) = (bos_id, user_id, assistant_id) {
        // Build token sequence directly using special token IDs
        let mut tokens: Vec<u32> = vec![bos];
        for msg in messages {
            match msg.role.as_str() {
                "user" => {
                    tokens.push(user_tok);
                    let encoded = tokenizer
                        .encode(msg.content.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
                    tokens.extend_from_slice(encoded.get_ids());
                }
                "assistant" => {
                    tokens.push(asst_tok);
                    let encoded = tokenizer
                        .encode(msg.content.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
                    tokens.extend_from_slice(encoded.get_ids());
                }
                "system" => {
                    let encoded = tokenizer
                        .encode(msg.content.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
                    tokens.extend_from_slice(encoded.get_ids());
                }
                _ => {}
            }
        }
        // End with assistant token to prompt generation
        tokens.push(asst_tok);
        Ok(tokens)
    } else {
        // Fallback: simple text template
        let mut prompt = String::new();
        for msg in messages {
            match msg.role.as_str() {
                "user" => prompt.push_str(&format!("User: {}\n\n", msg.content)),
                "assistant" => prompt.push_str(&format!("Assistant: {}\n\n", msg.content)),
                "system" => prompt.push_str(&format!("{}\n\n", msg.content)),
                _ => {}
            }
        }
        prompt.push_str("Assistant:");

        let encoding = tokenizer
            .encode(prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
        Ok(encoding.get_ids().to_vec())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    assert!(
        !args.input_file.is_empty() || args.interactive,
        "Either --input-file or --interactive must be specified"
    );

    // Parse runtime config options
    let attn_impl = match args.attn_impl.as_str() {
        "naive" => AttnImpl::Naive,
        "absorb" => AttnImpl::Absorb,
        other => panic!("Unknown --attn-impl: {other}. Use 'absorb' or 'naive'."),
    };
    let gemm_impl = match args.gemm_impl.as_str() {
        "bf16" => GemmImpl::Bf16,
        "fp8" => GemmImpl::Fp8,
        other => panic!("Unknown --gemm-impl: {other}. Use 'bf16' or 'fp8'."),
    };

    // Distributed setup (reads WORLD_SIZE/RANK/LOCAL_RANK env vars)
    let dist = DistributedContext::from_env();

    let device = if cfg!(feature = "cuda") {
        Device::new_cuda(dist.local_rank).context("Failed to initialize CUDA device")?
    } else {
        Device::Cpu
    };

    let cfg = RuntimeConfig {
        gemm_impl,
        attn_impl,
        dist: &dist,
    };

    // Suppress verbose output on non-rank-0 processes
    let is_rank0 = dist.rank == 0;

    if is_rank0 {
        println!("Using device: {:?}", device);
    }

    let config_str = std::fs::read_to_string(&args.config).context("Failed to read config")?;
    let model_args: ModelArgs = serde_json::from_str(&config_str).context("Failed to parse config")?;
    if is_rank0 {
        println!("Model config: {:?}", model_args);
    }

    if is_rank0 {
        println!("Building model...");
    }
    let mut model = Transformer::new(&model_args, &device, &dist, attn_impl).context("Failed to build model")?;

    let tokenizer_path = Path::new(&args.ckpt_path).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {e}"))?;

    // Checkpoint filename uses rank and world_size: model{rank}-mp{world_size}.safetensors
    let ckpt_file = Path::new(&args.ckpt_path).join(format!(
        "model{}-mp{}.safetensors",
        dist.rank, dist.world_size
    ));
    if ckpt_file.exists() {
        if is_rank0 {
            println!("Loading weights from {:?}...", ckpt_file);
        }
        model.load_safetensors(ckpt_file.to_str().unwrap())?;
        if is_rank0 {
            println!("Weights loaded.");
        }
    } else if is_rank0 {
        println!("Warning: No checkpoint found at {:?}", ckpt_file);
    }

    // EOS token: try DeepSeek's end-of-sentence first, fallback to </s>
    let eos_id = tokenizer
        .token_to_id("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>")
        .or_else(|| tokenizer.token_to_id("</s>"))
        .unwrap_or(2);

    // Warmup run (Python generate.py:118)
    if is_rank0 {
        println!("Warmup...");
    }
    {
        let warmup_text = "DeepSeek";
        let warmup_encoding = tokenizer
            .encode(warmup_text, true)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {e}"))?;
        let warmup_tokens = warmup_encoding.get_ids().to_vec();
        let _ = generate(&model, &[warmup_tokens], 2, u32::MAX, 1.0, &device, &cfg)?;
    }
    if is_rank0 {
        println!("Warmup done.");
    }

    if args.interactive {
        interactive_mode(&model, &tokenizer, args.max_new_tokens, eos_id, args.temperature, &device, &cfg)?;
    } else {
        batch_mode(&model, &tokenizer, &args.input_file, args.max_new_tokens, eos_id, args.temperature, &device, &cfg)?;
    }

    Ok(())
}

fn interactive_mode(
    model: &Transformer, tokenizer: &Tokenizer,
    max_new_tokens: usize, eos_id: u32, temperature: f64, device: &Device,
    cfg: &RuntimeConfig,
) -> Result<()> {
    let stdin = io::stdin();
    let mut messages: Vec<Message> = Vec::new();

    loop {
        print!(">>> ");
        io::stdout().flush()?;

        let mut line = String::new();
        stdin.lock().read_line(&mut line)?;
        let prompt = line.trim().to_string();

        if prompt == "/exit" { break; }
        if prompt == "/clear" { messages.clear(); println!("(cleared)"); continue; }
        if prompt.is_empty() { continue; }

        messages.push(Message { role: "user".into(), content: prompt });
        let prompt_tokens = apply_chat_template(tokenizer, &messages)?;
        let completions = generate(model, &[prompt_tokens], max_new_tokens, eos_id, temperature, device, cfg)?;
        let text = tokenizer.decode(&completions[0], true)
            .map_err(|e| anyhow::anyhow!("Decode error: {e}"))?;
        println!("{text}");
        messages.push(Message { role: "assistant".into(), content: text });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn batch_mode(
    model: &Transformer, tokenizer: &Tokenizer, input_file: &str,
    max_new_tokens: usize, eos_id: u32, temperature: f64, device: &Device,
    cfg: &RuntimeConfig,
) -> Result<()> {
    let content = std::fs::read_to_string(input_file).context("Failed to read input file")?;
    let prompts: Vec<&str> = content.lines().filter(|l| !l.is_empty()).collect();

    let prompt_tokens: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            apply_chat_template(tokenizer, &[Message { role: "user".into(), content: p.to_string() }])
        })
        .collect::<Result<Vec<_>>>()?;

    let completions = generate(model, &prompt_tokens, max_new_tokens, eos_id, temperature, device, cfg)?;

    for (prompt, completion) in prompts.iter().zip(completions.iter()) {
        let text = tokenizer.decode(completion, true)
            .map_err(|e| anyhow::anyhow!("Decode error: {e}"))?;
        println!("Prompt: {prompt}");
        println!("Completion: {text}\n");
    }
    Ok(())
}
