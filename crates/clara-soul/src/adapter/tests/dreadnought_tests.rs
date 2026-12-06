use dreadnought::model::{TransformerConfig, TransformerModel};
use dreadnought::tokenizer::BpeTokenizer;
use dreadnought_rotorquant::Mode as RotorQuantMode;
use dreadnought_spec::eagle3::Eagle3DraftHead;

use crate::memory::ContextMessage;

use super::super::{
    CancellationToken, DreadnoughtInferenceBackend, InferenceBackend, InferencePriority,
    InferenceRequest, SoulEventKind,
};
use super::mk_req;

#[test]
fn dreadnought_backend_uses_bpe_tokenizer_and_measures_ttft_streaming() {
    let backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
    assert!(backend.tokenizer().vocab_size() > 256);

    let req = InferenceRequest {
        request_id: "dn_bpe_1".into(),
        priority: InferencePriority::Interactive,
        messages: vec![ContextMessage {
            role: "user".into(),
            content: "the quick brown fox and the lazy dog".into(),
        }],
        max_new_tokens: 10,
        temperature: 0.0,
        cancellation: CancellationToken::new(),
    };

    let mut events = Vec::new();
    let resp = backend
        .infer_streaming(&req, &mut |ev| events.push(ev))
        .unwrap();

    assert_eq!(resp.backend, "Dreadnought");
    assert!(!resp.text.contains("[Dreadnought"));
    assert!(!resp.text.contains("logits_hash="));
    assert!(resp.exact_token_counts);
    assert_eq!(resp.completion_tokens, resp.token_ids.len());
    assert!(resp.completion_tokens > 0);
    assert!(resp.ttft_ms >= 0.0);
    assert!(resp.ttft_ms <= resp.total_ms + 1.0);
    assert_eq!(resp.text, backend.tokenizer().decode(&resp.token_ids));

    let streamed_text: String = events
        .iter()
        .filter_map(|ev| match ev {
            SoulEventKind::TextDelta(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text, resp.text);
    assert!(events
        .iter()
        .any(|ev| matches!(ev, SoulEventKind::ReasoningMeta(_))));
    assert!(events
        .iter()
        .any(|ev| matches!(ev, SoulEventKind::Usage { exact: true, .. })));
}

#[test]
fn dreadnought_inference_backend_loads_safetensors_checkpoint() {
    let tok = BpeTokenizer::default_byte_bpe();
    let cfg = TransformerConfig::tiny_byte_bpe(tok.vocab_size());
    let model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let draft = Eagle3DraftHead::new_deterministic(cfg.vocab_size, cfg.hidden_size, 3, 999);

    let model_bytes = model.to_safetensors_bytes();
    let draft_bytes = draft.to_safetensors_bytes();
    let backend = DreadnoughtInferenceBackend::from_safetensors(
        cfg,
        &model_bytes,
        Some(&draft_bytes),
        tok,
        RotorQuantMode::Rq3Iso,
        777,
    )
    .unwrap();

    let resp = backend
        .infer(&mk_req(
            "st_roundtrip",
            InferencePriority::Interactive,
            CancellationToken::new(),
        ))
        .unwrap();
    assert_eq!(resp.backend, "Dreadnought");
    assert!(resp.exact_token_counts);
    assert!(resp.completion_tokens > 0);
}

#[test]
fn dreadnought_chatml_aligns_context_window_pages_and_filters_eos_from_text() {
    let mut direct = [false; 256];
    for b in b'!'..=b'~' {
        direct[b as usize] = true;
    }
    for b in 161u8..=172u8 {
        direct[b as usize] = true;
    }
    for b in 174u8..=255u8 {
        direct[b as usize] = true;
    }
    let mut vocab_entries = Vec::new();
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        let ch = if direct[b as usize] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        let escaped = match ch {
            '"' => "\\\"".to_string(),
            '\\' => "\\\\".to_string(),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => format!("\\u{:04x}", c as u32),
            c => c.to_string(),
        };
        vocab_entries.push(format!("\"{escaped}\":{b}"));
    }
    let tok_json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [
                {{"id": 256, "content": "<|endoftext|>", "special": true}},
                {{"id": 257, "content": "<|im_start|>", "special": true}},
                {{"id": 258, "content": "<|im_end|>", "special": true}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        vocab_entries.join(",")
    );
    let tok = BpeTokenizer::from_hf_tokenizer_json(&tok_json).unwrap();
    assert!(tok.supports_chatml());
    let eos_id = tok.token_id("<|im_end|>").unwrap();
    assert_eq!(eos_id, 258);

    let mut cfg = TransformerConfig::tiny_byte_bpe(tok.vocab_size());
    cfg.max_seq_len = 8192;
    cfg.num_layers = 1;
    let base_model = TransformerModel::new_deterministic(cfg.clone(), 42);
    let base_bytes = base_model.to_safetensors_bytes();
    let parsed = dreadnought::safetensors::deserialize_safetensors(&base_bytes).unwrap();

    let mut rebuilt: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (name, view) in &parsed {
        let shape = view.shape.clone();
        let mut data = vec![0.0f32; view.to_f32_vec().unwrap().len()];
        if name == "model.embed_tokens.weight" || name == "model.norm.weight" {
            data.fill(1.0);
        } else if name == "lm_head.weight" {
            let h = cfg.hidden_size;
            for v in &mut data[eos_id as usize * h..(eos_id as usize + 1) * h] {
                *v = 10.0;
            }
        }
        rebuilt.push((name.clone(), shape, data));
    }
    let refs: Vec<(&str, &[usize], &[f32])> = rebuilt
        .iter()
        .map(|(n, s, d)| (n.as_str(), s.as_slice(), d.as_slice()))
        .collect();
    let model_bytes = dreadnought::safetensors::serialize_f32_safetensors(&refs).unwrap();

    let backend = DreadnoughtInferenceBackend::from_safetensors(
        cfg,
        &model_bytes,
        None,
        tok,
        RotorQuantMode::Rq3Iso,
        777,
    )
    .unwrap();

    // ChatML context_window aligns with the 4096 serving cap rather than 32768.
    assert_eq!(backend.context_window(), 4096);

    // Prompt > 512 tokens succeeds without OutOfPages panic (from_safetensors uses scaled max_pages)
    // and does not leak `<|im_end|>` into TextDelta or resp.text.
    let long_ctx = "x".repeat(600);
    let req = InferenceRequest {
        request_id: "chatml_eos".into(),
        priority: InferencePriority::Interactive,
        messages: vec![
            ContextMessage {
                role: "context_data".into(),
                content: long_ctx,
            },
            ContextMessage {
                role: "user".into(),
                content: "hi".into(),
            },
        ],
        max_new_tokens: 4,
        temperature: 0.0,
        cancellation: CancellationToken::new(),
    };
    let prompt_tokens = backend.encode_prompt_tokens(&req.messages);
    assert!(prompt_tokens.len() > 512);
    let decoded_prompt = backend.tokenizer().decode(&prompt_tokens);
    assert!(!decoded_prompt.contains("<|im_start|>context_data"));
    assert!(decoded_prompt.contains("<|im_start|>user\n"));

    let mut streamed_deltas = Vec::new();
    let resp = backend
        .infer_streaming(&req, &mut |ev| {
            if let SoulEventKind::TextDelta(t) = ev {
                streamed_deltas.push(t);
            }
        })
        .unwrap();

    assert_eq!(resp.token_ids, vec![eos_id]);
    assert_eq!(resp.completion_tokens, 1);
    assert!(!resp.text.contains("<|im_end|>"));
    assert!(resp.text.is_empty());
    assert!(streamed_deltas.concat().is_empty());
}

#[test]
fn dreadnought_non_chatml_context_window_aligns_with_4096_serving_cap() {
    let default_backend = DreadnoughtInferenceBackend::new(RotorQuantMode::Rq3Iso, 42, 777);
    assert_eq!(default_backend.context_window(), 512);

    let tok = BpeTokenizer::default_byte_bpe();
    assert!(!tok.supports_chatml());

    let mut cfg = TransformerConfig::tiny_byte_bpe(tok.vocab_size());
    cfg.max_seq_len = 8192;
    cfg.num_layers = 1;
    let model_bytes = TransformerModel::new_deterministic(cfg.clone(), 42).to_safetensors_bytes();

    let backend = DreadnoughtInferenceBackend::from_safetensors(
        cfg,
        &model_bytes,
        None,
        tok,
        RotorQuantMode::Rq3Iso,
        777,
    )
    .unwrap();
    assert_eq!(backend.context_window(), 4096);
}
