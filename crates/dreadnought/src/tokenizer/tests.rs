use super::*;

#[test]
fn default_byte_bpe_roundtrips_ascii_and_unicode() {
    let tok = BpeTokenizer::default_byte_bpe();
    assert!(tok.vocab_size() > 256);

    let samples = [
        "",
        "hello world",
        "the quick brown fox jumps over the lazy dog and the cat",
        "Dreadnought pure-Rust LLM inference: 100% deterministic! 🚀 日本語 café",
        "   \n\n  indentation and newlines  \t ",
    ];

    for text in samples {
        let ids = tok.encode(text);
        assert_eq!(tok.count_tokens(text), ids.len());
        for &id in &ids {
            assert!((id as usize) < tok.vocab_size());
        }
        assert_eq!(tok.decode(&ids), text);
    }

    let prose = "the quick brown fox jumps over the lazy dog and the other thing";
    assert!(
        tok.count_tokens(prose) < prose.len(),
        "expected BPE merges to compress English prose ({} vs {})",
        tok.count_tokens(prose),
        prose.len()
    );
}

#[test]
fn from_merges_respects_rank_priority_and_byte_fallback() {
    let tok = BpeTokenizer::from_merges(
        256,
        vec![
            (b"a".to_vec(), b"b".to_vec()),   // id 256 (rank 0)
            (b"b".to_vec(), b"c".to_vec()),   // id 257 (rank 1)
            (b"ab".to_vec(), b"c".to_vec()),  // id 258 (rank 2)
        ],
    );
    assert_eq!(tok.vocab_size(), 259);
    // "abc" merges "ab" first (rank 0) -> [256, 'c'], then "ab"+"c" (rank 2) -> [258]
    assert_eq!(tok.encode("abc"), vec![258]);
    assert_eq!(tok.decode(&[258]), "abc");

    // "aaa" merges left-to-right when rank ties
    let repeat_tok = BpeTokenizer::from_merges(256, vec![(b"a".to_vec(), b"a".to_vec())]);
    assert_eq!(repeat_tok.encode("aaa"), vec![256, b'a' as u32]);
    assert_eq!(repeat_tok.decode(&[256, b'a' as u32]), "aaa");

    // Out-of-range IDs in decode are safely skipped without panicking
    assert_eq!(repeat_tok.decode(&[b'x' as u32, 99999, b'y' as u32]), "xy");
}

#[test]
fn hf_tokenizer_json_gpt2_byte_level_special_tokens_and_chatml() {
    // Build a compact tokenizer.json testing:
    // - GPT-2 ByteLevel all 256 byte tokens (including space -> \u0120, newline -> \u010a)
    // - Array merges ["h", "i"] and string merges "\u0120 t"
    // - Special ChatML tokens <|endoftext|>, <|im_start|>, <|im_end|>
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
    let mut vocab_pairs = Vec::new();
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        let ch = if direct[b as usize] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(next_cp).unwrap();
            next_cp += 1;
            c
        };
        let s = ch.to_string();
        let escaped = serde_escape_for_test(&s);
        vocab_pairs.push(format!("\"{escaped}\":{b}"));
    }
    // Merged tokens
    vocab_pairs.push("\"hi\":256".to_string());
    vocab_pairs.push("\"\\u0120t\":257".to_string());
    vocab_pairs.push("\"\\u0120th\":258".to_string());

    let json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [
                {{"id": 259, "content": "<|endoftext|>", "special": true}},
                {{"id": 260, "content": "<|im_start|>", "special": true}},
                {{"id": 261, "content": "<|im_end|>", "special": true}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": [
                    ["h", "i"],
                    "\u0120 t",
                    ["\u0120t", "h"]
                ]
            }}
        }}"#,
        vocab_pairs.join(",")
    );

    let tok = BpeTokenizer::from_hf_tokenizer_json(&json).unwrap();
    assert!(tok.supports_chatml());
    assert_eq!(tok.token_id("<|im_start|>"), Some(260));
    assert_eq!(tok.token_id("<|im_end|>"), Some(261));
    assert_eq!(tok.token_id("<|endoftext|>"), Some(259));

    let chat = tok.format_chatml(&[("user", "hi there 🚀\n")]);
    assert!(chat.starts_with("<|im_start|>user\nhi there 🚀\n<|im_end|>\n<|im_start|>assistant\n"));

    let ids = tok.encode(&chat);
    assert_eq!(ids[0], 260); // <|im_start|>
    assert!(ids.contains(&256)); // "hi" merged
    assert!(ids.contains(&258)); // " th" merged via GPT-2 Ġt + h
    assert!(ids.contains(&261)); // <|im_end|>
    assert_eq!(tok.decode(&ids), chat);
}

#[test]
fn hf_tokenizer_json_non_special_added_tokens_encode_atomically() {
    let mut vocab_pairs = Vec::new();
    for b in b'!'..=b'~' {
        let s = (b as char).to_string();
        let escaped = serde_escape_for_test(&s);
        vocab_pairs.push(format!("\"{escaped}\":{b}"));
    }
    vocab_pairs.push("\"\\u0120\":32".to_string());

    let json = format!(
        r#"{{
            "version": "1.0",
            "added_tokens": [
                {{"id": 256, "content": "<think>", "special": false, "normalized": false}},
                {{"id": 257, "content": "</think>", "special": false}},
                {{"id": 258, "content": "<tool_call>", "special": false, "normalized": false}},
                {{"id": 259, "content": "<norm_only>", "special": false, "normalized": true}}
            ],
            "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": []
            }}
        }}"#,
        vocab_pairs.join(",")
    );

    let tok = BpeTokenizer::from_hf_tokenizer_json(&json).unwrap();
    let encoded = tok.encode("<think>hi</think><tool_call>");
    assert_eq!(encoded, vec![256, b'h' as u32, b'i' as u32, 257, 258]);
    assert_eq!(tok.decode(&encoded), "<think>hi</think><tool_call>");

    // Normalized non-special added tokens should not bypass normal BPE tokenization.
    let norm_encoded = tok.encode("<norm_only>");
    assert_ne!(norm_encoded, vec![259]);
    assert_eq!(tok.decode(&norm_encoded), "<norm_only>");
}

#[test]
fn hf_tokenizer_json_rejects_excessive_token_id() {
    let json = r#"{
        "model": {
            "type": "BPE",
            "vocab": {"a": 4294967295},
            "merges": []
        }
    }"#;
    let err = BpeTokenizer::from_hf_tokenizer_json(json).unwrap_err();
    assert!(err.contains("exceeds max supported vocab index"));
}

fn serde_escape_for_test(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7E => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}
