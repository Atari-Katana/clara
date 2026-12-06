use std::path::PathBuf;

use dreadnought::engine::{fnv1a_logits_hash, Engine, GenerationConfig, ENGINE_NAME};
use dreadnought::model::{
    TransformerConfig, TransformerModel, DEFAULT_DRAFT_MODEL_REPO, DEFAULT_MODEL_REPO,
};
use dreadnought::sampler::SamplingParams;
use dreadnought::tokenizer::BpeTokenizer;

fn active_features() -> Vec<&'static str> {
    [
        #[cfg(feature = "cuda")]
        "cuda",
        #[cfg(feature = "dreadnought-sglang-core")]
        "dreadnought-sglang-core",
        #[cfg(feature = "dreadnought-rotorquant")]
        "dreadnought-rotorquant",
        #[cfg(feature = "dreadnought-spec")]
        "dreadnought-spec",
    ]
    .into_iter()
    .collect()
}

fn format_and_encode_prompt(
    tokenizer: &BpeTokenizer,
    prompt_text: &str,
    max_seq_len: usize,
) -> Vec<u32> {
    let formatted = if tokenizer.supports_chatml() {
        tokenizer.format_chatml(&[("user", prompt_text)])
    } else {
        prompt_text.to_string()
    };
    let mut prompt_ids = tokenizer.encode(&formatted);
    if prompt_ids.is_empty() {
        prompt_ids.push(0);
    }
    if max_seq_len > 1 && prompt_ids.len() >= max_seq_len {
        let keep = max_seq_len - 1;
        let start = prompt_ids.len() - keep;
        prompt_ids = prompt_ids[start..].to_vec();
    } else if max_seq_len == 1 && prompt_ids.len() > 1 {
        prompt_ids.truncate(1);
    }
    prompt_ids
}

#[cfg(feature = "cuda")]
fn run_hf_dir_cuda(
    model_dir: &std::path::Path,
    prompt_text: &str,
    max_tokens: usize,
) {
    use std::io::Write;
    let t_load = std::time::Instant::now();
    eprintln!(
        "{ENGINE_NAME} loading HF model onto CUDA GPU (BF16) from {}...",
        model_dir.display()
    );
    let (model, meta) = dreadnought::cuda::CudaTransformerModel::from_hf_dir(model_dir, 0)
        .unwrap_or_else(|e| {
            eprintln!("{ENGINE_NAME} failed to load CUDA HF model: {e}");
            std::process::exit(1);
        });
    let tokenizer =
        BpeTokenizer::from_hf_tokenizer_file(&model_dir.join("tokenizer.json")).unwrap_or_else(
            |e| {
                eprintln!(
                    "{ENGINE_NAME} failed to load tokenizer.json in {}: {e}",
                    model_dir.display()
                );
                std::process::exit(1);
            },
        );
    let cfg = meta.config.clone();
    let max_ctx = cfg.max_seq_len.min(4096);
    let prompt_ids = format_and_encode_prompt(&tokenizer, prompt_text, max_ctx);
    let effective_max_tokens = max_tokens.min(max_ctx.saturating_sub(prompt_ids.len())).max(1);
    let mut stop_token_ids = Vec::new();
    if let Some(eos) = meta.eos_token_id {
        stop_token_ids.push(eos);
    }
    for tok in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.token_id(tok) {
            if !stop_token_ids.contains(&id) {
                stop_token_ids.push(id);
            }
        }
    }
    eprintln!(
        "{ENGINE_NAME} loaded CUDA BF16 model on '{}' in {:.2}s",
        model.device_info().name,
        t_load.elapsed().as_secs_f64()
    );
    let mut kv = model.new_kv_cache(max_ctx).unwrap_or_else(|e| {
        eprintln!("{ENGINE_NAME} failed to allocate VRAM KV cache: {e}");
        std::process::exit(1);
    });
    let mut pending_utf8 = Vec::new();
    let out = model
        .generate_streaming(
            &prompt_ids,
            &dreadnought::cuda::CudaGenerationConfig {
                max_new_tokens: effective_max_tokens,
                sampling: SamplingParams::greedy(),
                stop_token_ids: stop_token_ids.clone(),
            },
            &mut kv,
            &mut |tok_id, _| {
                if stop_token_ids.contains(&tok_id) {
                    return true;
                }
                if let Some(bytes) = tokenizer.token_bytes(tok_id) {
                    pending_utf8.extend_from_slice(bytes);
                    if let Ok(s) = std::str::from_utf8(&pending_utf8) {
                        print!("{s}");
                        let _ = std::io::stdout().flush();
                        pending_utf8.clear();
                    }
                }
                true
            },
        )
        .unwrap_or_else(|e| {
            eprintln!("{ENGINE_NAME} CUDA generation failed: {e}");
            std::process::exit(1);
        });
    if !pending_utf8.is_empty() {
        print!("{}", String::from_utf8_lossy(&pending_utf8));
    }
    println!();
    let decode_secs = ((out.total_ms - out.ttft_ms) / 1000.0).max(1e-6);
    let tok_s = out.generated_tokens.len().saturating_sub(1) as f64 / decode_secs;
    println!(
        "{ENGINE_NAME} CUDA BF16 ({}) | prompt_toks={} gen_toks={} ttft_ms={:.1} total_ms={:.1} decode_tok_s={:.2} logits_hash=0x{:016x}",
        model.device_info().name,
        out.prompt_tokens,
        out.generated_tokens.len(),
        out.ttft_ms,
        out.total_ms,
        tok_s,
        fnv1a_logits_hash(&[out.final_logits]),
    );
}

fn run_hf_dir_mode(
    model_dir: PathBuf,
    draft_dir: Option<PathBuf>,
    prompt_text: String,
    max_tokens: usize,
) {
    #[cfg(feature = "cuda")]
    {
        if draft_dir.is_some() {
            eprintln!(
                "{ENGINE_NAME} info: running native CUDA BF16 target inference (--draft-dir ignored on GPU decode path)"
            );
        }
        run_hf_dir_cuda(&model_dir, &prompt_text, max_tokens);
    }

    #[cfg(not(feature = "cuda"))]
    {
    let t_load = std::time::Instant::now();
    eprintln!(
        "{ENGINE_NAME} loading HF model from {}...",
        model_dir.display()
    );
    let (model, meta) = TransformerModel::from_hf_dir(&model_dir).unwrap_or_else(|e| {
        eprintln!(
            "{ENGINE_NAME} failed to load HF model dir {}: {e}",
            model_dir.display()
        );
        std::process::exit(1);
    });
    let tokenizer =
        BpeTokenizer::from_hf_tokenizer_file(&model_dir.join("tokenizer.json")).unwrap_or_else(
            |e| {
                eprintln!(
                    "{ENGINE_NAME} failed to load tokenizer.json in {}: {e}",
                    model_dir.display()
                );
                std::process::exit(1);
            },
        );

    let cfg = meta.config;
    println!(
        "{ENGINE_NAME} loaded HF model dir={} | layers={} heads={}/{} head_dim={} vocab={} tokenizer_vocab={}",
        model_dir.display(),
        cfg.num_layers,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        cfg.vocab_size,
        tokenizer.vocab_size()
    );

    let prompt_ids = format_and_encode_prompt(&tokenizer, &prompt_text, cfg.max_seq_len);
    let effective_max_tokens = max_tokens
        .min(cfg.max_seq_len.saturating_sub(prompt_ids.len()))
        .max(1);
    let eos = meta
        .eos_token_id
        .or_else(|| tokenizer.token_id("<|im_end|>"));

    #[cfg(all(
        feature = "dreadnought-sglang-core",
        feature = "dreadnought-rotorquant",
        feature = "dreadnought-spec"
    ))]
    if let Some(ref ddir) = draft_dir {
        eprintln!(
            "{ENGINE_NAME} loading EAGLE-3 draft model from {}...",
            ddir.display()
        );
        let mut draft = dreadnought_spec::eagle3::Eagle3HfDraftModel::from_hf_dir(
            ddir,
            model.embed_tokens_arc(),
            999,
        )
        .unwrap_or_else(|e| {
            eprintln!(
                "{ENGINE_NAME} failed to load HF EAGLE-3 draft dir {}: {e}",
                ddir.display()
            );
            std::process::exit(1);
        });
        eprintln!(
            "{ENGINE_NAME} loaded model + tokenizer + EAGLE-3 draft in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );
        let fusion_layers = if cfg.num_layers == 36 {
            vec![2, 17, 33]
        } else {
            vec![0, cfg.num_layers / 2, cfg.num_layers.saturating_sub(1)]
        };
        let max_pages = (prompt_ids.len() + effective_max_tokens + 4)
            .div_ceil(4)
            .max((cfg.max_seq_len.min(4096) / 4).max(128));
        let mut serving = dreadnought::serving::DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            max_pages,
            4,
            dreadnought_rotorquant::Mode::Rq3Iso,
            777,
            0,
        );
        let spec_cfg = dreadnought_spec::eagle3::Eagle3Config {
            draft_steps: 4,
            fusion_layers,
            temperature: 0.0,
            seed: 2026,
        };
        let (tokens, logits, stats) = serving.serve_speculative(
            &prompt_ids,
            effective_max_tokens,
            eos,
            &mut draft,
            &spec_cfg,
        );
        let text = tokenizer.decode(&tokens);
        println!(
            "{ENGINE_NAME} HF unified (rq3_iso + eagle3 + radix) | prompt_toks={} gen_toks={} logits_hash=0x{:016x} kv_ratio={:.2}x draft_acc={:.2}%",
            prompt_ids.len(),
            tokens.len(),
            fnv1a_logits_hash(&logits),
            serving.pool_compression_ratio(),
            stats.acceptance_rate() * 100.0
        );
        println!("{text}");
        return;
    }

    #[cfg(not(all(
        feature = "dreadnought-sglang-core",
        feature = "dreadnought-rotorquant",
        feature = "dreadnought-spec"
    )))]
    if draft_dir.is_some() {
        eprintln!(
            "{ENGINE_NAME} warning: --draft-dir ignored because unified features (dreadnought-sglang-core, dreadnought-rotorquant, dreadnought-spec) are not all enabled"
        );
    }
    eprintln!(
        "{ENGINE_NAME} loaded model + tokenizer in {:.2}s",
        t_load.elapsed().as_secs_f64()
    );
    let engine = Engine::new(model);
    let gen_cfg = GenerationConfig {
        max_new_tokens: effective_max_tokens,
        sampling: SamplingParams::greedy(),
        eos_token_id: eos,
    };
    let out = engine.generate(&prompt_ids, &gen_cfg);
    let text = tokenizer.decode(&out.generated_tokens);
    println!(
        "{ENGINE_NAME} HF baseline AR | prompt_toks={} gen_toks={} logits_hash=0x{:016x}",
        prompt_ids.len(),
        out.generated_tokens.len(),
        fnv1a_logits_hash(&out.step_logits)
    );
    println!("{text}");
    }
}

#[derive(Debug, PartialEq, Eq)]
struct CliArgs {
    model_dir: Option<PathBuf>,
    draft_dir: Option<PathBuf>,
    prompt_text: String,
    max_tokens: usize,
}

fn parse_cli_args(args: &[String]) -> Result<CliArgs, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut draft_dir: Option<PathBuf> = None;
    let mut prompt_text = "Hello Dreadnought!".to_string();
    let mut max_tokens = 16usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "--model-dir requires a path".to_string())?;
                model_dir = Some(PathBuf::from(p));
                i += 2;
            }
            "--draft-dir" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "--draft-dir requires a path".to_string())?;
                draft_dir = Some(PathBuf::from(p));
                i += 2;
            }
            "--prompt" => {
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "--prompt requires text".to_string())?;
                prompt_text = p.clone();
                i += 2;
            }
            "--max-tokens" => {
                let n = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| "--max-tokens requires a positive integer".to_string())?;
                max_tokens = n;
                i += 2;
            }
            other => return Err(format!("Unknown dreadnought argument: {other}")),
        }
    }

    Ok(CliArgs {
        model_dir,
        draft_dir,
        prompt_text,
        max_tokens,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = parse_cli_args(&args).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });

    if let Some(mdir) = cli.model_dir {
        run_hf_dir_mode(mdir, cli.draft_dir, cli.prompt_text, cli.max_tokens);
        return;
    }
    if cli.draft_dir.is_some() {
        eprintln!(
            "{ENGINE_NAME} warning: --draft-dir requires --model-dir; ignoring draft dir in synthetic tiny_test mode"
        );
    }

    let cfg = TransformerConfig::tiny_test();
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let engine = Engine::new(model.clone());
    let features = active_features();
    let feature_label = if features.is_empty() {
        "none (baseline AR)".to_string()
    } else {
        features.join(", ")
    };

    println!("{}", engine.banner());
    println!(
        "{ENGINE_NAME} default HuggingFace models: target={DEFAULT_MODEL_REPO} (7.49 GiB BF16, <16 GB VRAM) | draft={DEFAULT_DRAFT_MODEL_REPO} (416.7 MiB BF16, <1 GB VRAM)"
    );
    println!("{ENGINE_NAME} active features: {feature_label}");

    let prompt = [1u32, 5, 12, 3, 27, 8];
    let gen_cfg = GenerationConfig {
        max_new_tokens: 8,
        sampling: SamplingParams::greedy(),
        eos_token_id: None,
    };
    let out = engine.generate(&prompt, &gen_cfg);
    println!(
        "{ENGINE_NAME} baseline AR | generated={:?} | logits_hash=0x{:016x}",
        out.generated_tokens,
        fnv1a_logits_hash(&out.step_logits)
    );

    #[cfg(all(
        feature = "dreadnought-sglang-core",
        feature = "dreadnought-rotorquant",
        feature = "dreadnought-spec"
    ))]
    {
        let mut serving = dreadnought::serving::DreadnoughtServingEngine::new_with_rotorquant(
            model,
            4,
            64,
            4,
            dreadnought_rotorquant::Mode::Rq3Iso,
            777,
            0,
        );
        let mut draft = dreadnought_spec::eagle3::Eagle3DraftHead::new_deterministic(
            cfg.vocab_size,
            cfg.hidden_size,
            3,
            999,
        );
        let spec_cfg = dreadnought_spec::eagle3::Eagle3Config::default();
        let (spec_tokens, spec_logits, stats) =
            serving.serve_speculative(&prompt, 8, None, &mut draft, &spec_cfg);
        println!(
            "{ENGINE_NAME} unified loop (rq3_iso + eagle3 + radix) | generated={:?} | logits_hash=0x{:016x} | kv_ratio={:.2}x | draft_acc={:.2}%",
            spec_tokens,
            fnv1a_logits_hash(&spec_logits),
            serving.pool_compression_ratio(),
            stats.acceptance_rate() * 100.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    #[test]
    fn parse_cli_args_accepts_valid_flags() {
        let parsed = parse_cli_args(&s(&[
            "--model-dir",
            "/tmp/model",
            "--draft-dir",
            "/tmp/draft",
            "--prompt",
            "hi",
            "--max-tokens",
            "32",
        ]))
        .unwrap();
        assert_eq!(parsed.model_dir, Some(PathBuf::from("/tmp/model")));
        assert_eq!(parsed.draft_dir, Some(PathBuf::from("/tmp/draft")));
        assert_eq!(parsed.prompt_text, "hi");
        assert_eq!(parsed.max_tokens, 32);
    }

    #[test]
    fn parse_cli_args_rejects_zero_max_tokens_and_missing_values() {
        assert!(parse_cli_args(&s(&["--max-tokens", "0"])).is_err());
        assert!(parse_cli_args(&s(&["--max-tokens", "abc"])).is_err());
        assert!(parse_cli_args(&s(&["--model-dir"])).is_err());
        assert!(parse_cli_args(&s(&["--draft-dir"])).is_err());
        assert!(parse_cli_args(&s(&["--prompt"])).is_err());
        assert!(parse_cli_args(&s(&["--unknown"])).is_err());
    }
}
