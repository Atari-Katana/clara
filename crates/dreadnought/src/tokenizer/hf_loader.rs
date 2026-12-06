use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::bpe::BpeTokenizer;
use crate::safetensors::{parse_json, JsonValue};

impl BpeTokenizer {
    /// Loads a [`BpeTokenizer`] from a Hugging Face `tokenizer.json` file on disk.
    pub fn from_hf_tokenizer_file(path: &Path) -> Result<Self, String> {
        let json = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_hf_tokenizer_json(&json)
    }

    /// Parses a Hugging Face ByteLevel BPE `tokenizer.json` payload (supporting both `["a", "b"]`
    /// Qwen3-style merge arrays and `"a b"` merge strings, plus `added_tokens`).
    pub fn from_hf_tokenizer_json(json: &str) -> Result<Self, String> {
        let root = parse_json(json)?;
        let model = root
            .get("model")
            .ok_or_else(|| "tokenizer.json missing 'model' object".to_string())?;
        let vocab_entries = model
            .get("vocab")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "tokenizer.json 'model.vocab' must be an object".to_string())?;

        const MAX_HF_VOCAB_ID: usize = 4_194_304;
        let u2b = gpt2_unicode_to_byte_map();
        let mut max_id = 0usize;
        let mut str_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab_entries.len() + 64);
        let mut model_tokens: Vec<(String, u32)> = Vec::with_capacity(vocab_entries.len());

        for (tok_str, val) in vocab_entries {
            let id = val.as_u32().ok_or_else(|| {
                format!("non-integer token ID for '{tok_str}' in tokenizer.json")
            })?;
            if (id as usize) > MAX_HF_VOCAB_ID {
                return Err(format!(
                    "token ID {id} for '{tok_str}' exceeds max supported vocab index {MAX_HF_VOCAB_ID}"
                ));
            }
            max_id = max_id.max(id as usize);
            str_to_id.insert(tok_str.clone(), id);
            model_tokens.push((tok_str.clone(), id));
        }

        let mut added: Vec<(u32, String, bool, bool)> = Vec::new();
        if let Some(arr) = root.get("added_tokens").and_then(JsonValue::as_array) {
            for item in arr {
                let Some(id) = item.get("id").and_then(JsonValue::as_u32) else {
                    continue;
                };
                if (id as usize) > MAX_HF_VOCAB_ID {
                    return Err(format!(
                        "added_token ID {id} exceeds max supported vocab index {MAX_HF_VOCAB_ID}"
                    ));
                }
                let Some(content) = item.get("content").and_then(JsonValue::as_str) else {
                    continue;
                };
                let special = item
                    .get("special")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                let normalized = item
                    .get("normalized")
                    .and_then(JsonValue::as_bool)
                    .unwrap_or(false);
                max_id = max_id.max(id as usize);
                added.push((id, content.to_string(), special, normalized));
            }
        }

        let mut vocab = vec![Vec::new(); max_id + 1];
        let mut byte_to_token = [0u32; 256];
        let mut byte_seen = [false; 256];

        for (tok_str, id) in model_tokens {
            let bytes = decode_gpt2_token_bytes(&tok_str, &u2b);
            if bytes.len() == 1 {
                let b = bytes[0] as usize;
                if !byte_seen[b] {
                    byte_to_token[b] = id;
                    byte_seen[b] = true;
                }
            }
            vocab[id as usize] = bytes;
        }

        let mut special_tokens = Vec::new();
        let mut token_str_to_id = str_to_id.clone();
        for (id, content, is_special, is_normalized) in added {
            vocab[id as usize] = content.as_bytes().to_vec();
            token_str_to_id.insert(content.clone(), id);
            if (is_special || !is_normalized) && !content.is_empty() {
                special_tokens.push((content, id));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let merges_arr = model
            .get("merges")
            .and_then(JsonValue::as_array)
            .unwrap_or(&[]);
        let mut merge_ranks = HashMap::with_capacity(merges_arr.len());
        let mut scratch_merged = String::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            let pair: Option<(&str, &str)> = if let Some(arr) = entry.as_array() {
                if arr.len() >= 2 {
                    match (arr[0].as_str(), arr[1].as_str()) {
                        (Some(l), Some(r)) => Some((l, r)),
                        _ => None,
                    }
                } else {
                    None
                }
            } else if let Some(s) = entry.as_str() {
                s.split_once(' ')
            } else {
                None
            };

            let Some((left, right)) = pair else {
                continue;
            };
            let Some(&left_id) = str_to_id.get(left) else {
                continue;
            };
            let Some(&right_id) = str_to_id.get(right) else {
                continue;
            };
            scratch_merged.clear();
            scratch_merged.push_str(left);
            scratch_merged.push_str(right);
            if let Some(&merged_id) = str_to_id.get(&scratch_merged) {
                merge_ranks
                    .entry((left_id, right_id))
                    .or_insert((rank, merged_id));
            }
        }

        Ok(Self {
            base_vocab: vocab.len(),
            vocab,
            merge_ranks,
            byte_to_token,
            hf_byte_level: true,
            special_tokens,
            token_str_to_id,
        })
    }
}

fn gpt2_unicode_to_byte_map() -> HashMap<char, u8> {
    let mut map = HashMap::with_capacity(256);
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
        map.insert(b as char, b);
    }
    for b in 161u8..=172u8 {
        is_direct[b as usize] = true;
        map.insert(b as char, b);
    }
    for b in 174u8..=255u8 {
        is_direct[b as usize] = true;
        map.insert(b as char, b);
    }
    let mut next_cp = 256u32;
    for b in 0u16..=255 {
        if !is_direct[b as usize] {
            if let Some(ch) = char::from_u32(next_cp) {
                map.insert(ch, b as u8);
            }
            next_cp += 1;
        }
    }
    map
}

fn decode_gpt2_token_bytes(token: &str, u2b: &HashMap<char, u8>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(token.len());
    let mut utf8_tmp = [0u8; 4];
    for ch in token.chars() {
        if let Some(&b) = u2b.get(&ch) {
            bytes.push(b);
        } else {
            let s = ch.encode_utf8(&mut utf8_tmp);
            bytes.extend_from_slice(s.as_bytes());
        }
    }
    bytes
}

/// Losslessly segments plain text into GPT-2/Qwen-style pre-token chunks so a single leading
/// ASCII space stays attached to the following word/number (`" world"`) while newlines and
/// extra spaces stay clean and fast for BPE merging.
pub(super) fn split_hf_pretokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        // Group runs of newlines
        if matches!(bytes[i], b'\r' | b'\n') {
            let start = i;
            while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
                i += 1;
            }
            out.push(&text[start..i]);
            continue;
        }

        // Attach a single leading space if followed by non-whitespace, or consume remaining spaces
        if bytes[i] == b' ' {
            let next_non_space = i + 1;
            if next_non_space < bytes.len() && !bytes[next_non_space].is_ascii_whitespace() {
                let start = i;
                i += 1;
                let rest = &text[i..];
                if let Some(ch) = rest.chars().next() {
                    if ch.is_alphanumeric() {
                        for c in rest.chars() {
                            if c.is_alphanumeric() {
                                i += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                    } else {
                        i += ch.len_utf8();
                    }
                }
                out.push(&text[start..i]);
                continue;
            } else {
                let start = i;
                while i < bytes.len() && bytes[i] == b' ' && (i + 1 >= bytes.len() || bytes[i + 1] == b' ') {
                    i += 1;
                }
                if i == start {
                    i += 1;
                }
                out.push(&text[start..i]);
                continue;
            }
        }

        let start = i;
        let rest = &text[i..];
        let mut chars = rest.chars();
        if let Some(first) = chars.next() {
            if first.is_alphanumeric() {
                for c in rest.chars() {
                    if c.is_alphanumeric() {
                        i += c.len_utf8();
                    } else {
                        break;
                    }
                }
            } else {
                i += first.len_utf8();
            }
        }
        out.push(&text[start..i]);
    }
    out
}
