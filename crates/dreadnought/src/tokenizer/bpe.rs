use std::collections::HashMap;

use super::hf_loader::split_hf_pretokens;

/// Pure-Rust byte-level BPE tokenizer supporting lossless UTF-8 round-tripping via
/// 256-byte fallback plus an ordered merge table and optional Hugging Face `tokenizer.json`
/// special tokens / GPT-2 byte-level encoding.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    pub(super) base_vocab: usize,
    pub(super) vocab: Vec<Vec<u8>>,
    pub(super) merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    pub(super) byte_to_token: [u32; 256],
    pub(super) hf_byte_level: bool,
    pub(super) special_tokens: Vec<(String, u32)>,
    pub(super) token_str_to_id: HashMap<String, u32>,
}

impl BpeTokenizer {
    /// Builds a [`BpeTokenizer`] from `base_vocab` byte/base tokens and an ordered list of
    /// `(left, right)` byte-sequence merges.
    pub fn from_merges(base_vocab: usize, merges: Vec<(Vec<u8>, Vec<u8>)>) -> Self {
        let base_vocab = base_vocab.max(1);
        let mut vocab = Vec::with_capacity(base_vocab + merges.len());
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(base_vocab + merges.len());
        let mut byte_to_token = [0u32; 256];

        for i in 0..base_vocab {
            if i < 256 {
                let bytes = vec![i as u8];
                token_to_id.insert(bytes.clone(), i as u32);
                vocab.push(bytes);
            } else {
                vocab.push(Vec::new());
            }
        }
        for (b, slot) in byte_to_token.iter_mut().enumerate() {
            *slot = (b % base_vocab) as u32;
        }

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, (left, right)) in merges.into_iter().enumerate() {
            let Some(&left_id) = token_to_id.get(&left) else {
                continue;
            };
            let Some(&right_id) = token_to_id.get(&right) else {
                continue;
            };
            let mut merged = Vec::with_capacity(left.len() + right.len());
            merged.extend_from_slice(&left);
            merged.extend_from_slice(&right);

            let merged_id = if let Some(&existing) = token_to_id.get(&merged) {
                existing
            } else {
                let id = vocab.len() as u32;
                vocab.push(merged.clone());
                token_to_id.insert(merged, id);
                id
            };
            merge_ranks.entry((left_id, right_id)).or_insert((rank, merged_id));
        }

        Self {
            base_vocab,
            vocab,
            merge_ranks,
            byte_to_token,
            hf_byte_level: false,
            special_tokens: Vec::new(),
            token_str_to_id: HashMap::new(),
        }
    }

    /// Returns a deterministic default byte-level BPE tokenizer with 256 byte fallback tokens
    /// plus common English bigram and subword merges (`vocab_size >= 256`).
    pub fn default_byte_bpe() -> Self {
        let raw_merges: &[(&[u8], &[u8])] = &[
            // Common English bigrams
            (b"t", b"h"),
            (b"h", b"e"),
            (b"i", b"n"),
            (b"e", b"r"),
            (b"a", b"n"),
            (b"r", b"e"),
            (b"o", b"n"),
            (b"a", b"t"),
            (b"e", b"n"),
            (b"n", b"d"),
            (b"t", b"i"),
            (b"e", b"s"),
            (b"o", b"r"),
            (b"t", b"e"),
            (b"o", b"f"),
            (b"e", b"d"),
            (b"i", b"s"),
            (b"i", b"t"),
            (b"a", b"l"),
            (b"a", b"r"),
            (b"s", b"t"),
            (b"t", b"o"),
            (b"n", b"t"),
            (b"n", b"g"),
            (b"s", b"e"),
            (b"h", b"a"),
            (b"a", b"s"),
            (b"o", b"u"),
            (b"i", b"o"),
            (b"l", b"e"),
            (b"v", b"e"),
            (b"c", b"o"),
            (b"m", b"e"),
            (b"d", b"e"),
            (b"h", b"i"),
            (b"r", b"i"),
            (b"r", b"o"),
            (b"i", b"c"),
            (b"n", b"e"),
            (b"e", b"a"),
            (b"r", b"a"),
            (b"c", b"e"),
            (b"l", b"i"),
            (b"c", b"h"),
            (b"l", b"l"),
            (b"b", b"e"),
            (b"m", b"a"),
            (b"s", b"i"),
            (b"o", b"m"),
            (b"u", b"r"),
            // Space-prefixed common starts and whitespace
            (b" ", b"t"),
            (b" ", b"a"),
            (b" ", b"i"),
            (b" ", b"s"),
            (b" ", b"o"),
            (b" ", b"w"),
            (b" ", b"c"),
            (b" ", b"b"),
            (b" ", b"p"),
            (b" ", b"f"),
            (b" ", b"h"),
            (b" ", b"m"),
            (b" ", b"d"),
            (b" ", b"r"),
            (b" ", b"l"),
            (b" ", b" "),
            (b"\n", b"\n"),
            // Higher-order frequent subwords built from earlier merges
            (b"th", b"e"),
            (b"an", b"d"),
            (b"in", b"g"),
            (b"io", b"n"),
            (b"ti", b"on"),
            (b"en", b"t"),
            (b"fo", b"r"),
            (b"he", b"r"),
            (b"te", b"r"),
            (b"ha", b"t"),
            (b"th", b"a"),
            (b"er", b"e"),
            (b"at", b"e"),
            (b"hi", b"s"),
            (b"co", b"n"),
            (b"re", b"s"),
            (b"ve", b"r"),
            (b"al", b"l"),
            (b"on", b"s"),
            (b"th", b"at"),
            (b"wi", b"th"),
            (b"th", b"is"),
            (b" ", b"the"),
            (b" ", b"and"),
            (b" ", b"to"),
            (b" ", b"of"),
            (b" ", b"in"),
            (b" ", b"is"),
            (b" ", b"it"),
        ];

        let merges = raw_merges
            .iter()
            .map(|(l, r)| (l.to_vec(), r.to_vec()))
            .collect();
        Self::from_merges(256, merges)
    }

    /// Encodes `text` into a sequence of BPE token IDs (splitting around special tokens and
    /// word boundaries when loaded from a Hugging Face `tokenizer.json`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if self.special_tokens.is_empty() {
            return self.encode_plain_text(text);
        }

        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut next_hit: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(rel) = rest.find(tok.as_str()) {
                    let candidate = (rel, tok.len(), *id);
                    if next_hit.is_none_or(|(best_rel, best_len, _)| {
                        rel < best_rel || (rel == best_rel && tok.len() > best_len)
                    }) {
                        next_hit = Some(candidate);
                    }
                    if rel == 0 {
                        break;
                    }
                }
            }

            match next_hit {
                Some((rel, tok_len, id)) => {
                    if rel > 0 {
                        out.extend(self.encode_plain_text(&rest[..rel]));
                    }
                    out.push(id);
                    pos += rel + tok_len;
                }
                None => {
                    out.extend(self.encode_plain_text(rest));
                    break;
                }
            }
        }
        out
    }

    fn encode_plain_text(&self, text: &str) -> Vec<u32> {
        if !self.hf_byte_level {
            return self.encode_bpe_bytes(text.as_bytes());
        }
        let mut out = Vec::new();
        for chunk in split_hf_pretokens(text) {
            out.extend(self.encode_bpe_bytes(chunk.as_bytes()));
        }
        out
    }

    fn encode_bpe_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        let mut tokens: Vec<u32> = bytes
            .iter()
            .map(|&b| {
                if self.hf_byte_level {
                    self.byte_to_token[b as usize]
                } else if self.base_vocab >= 256 {
                    b as u32
                } else {
                    (b as usize % self.base_vocab) as u32
                }
            })
            .collect();

        if tokens.len() < 2 || self.merge_ranks.is_empty() {
            return tokens;
        }

        let mut next = Vec::with_capacity(tokens.len());
        loop {
            let mut best: Option<(usize, (u32, u32), u32)> = None;
            for pair in tokens.windows(2) {
                let key = (pair[0], pair[1]);
                if let Some(&(rank, merged_id)) = self.merge_ranks.get(&key) {
                    if best.is_none_or(|(best_rank, _, _)| rank < best_rank) {
                        best = Some((rank, key, merged_id));
                    }
                }
            }

            let Some((_, best_pair, merged_id)) = best else {
                break;
            };

            next.clear();
            let mut i = 0;
            while i < tokens.len() {
                if i + 1 < tokens.len() && tokens[i] == best_pair.0 && tokens[i + 1] == best_pair.1
                {
                    next.push(merged_id);
                    i += 2;
                } else {
                    next.push(tokens[i]);
                    i += 1;
                }
            }
            std::mem::swap(&mut tokens, &mut next);
            if tokens.len() < 2 {
                break;
            }
        }

        tokens
    }

    /// Looks up the token ID for a token or special-token string when known.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_str_to_id.get(token).copied()
    }

    /// Returns `true` when this tokenizer includes Qwen/ChatML `<|im_start|>` and `<|im_end|>` markers.
    pub fn supports_chatml(&self) -> bool {
        self.token_str_to_id.contains_key("<|im_start|>")
            && self.token_str_to_id.contains_key("<|im_end|>")
    }

    /// Formats `(role, content)` turns into a ChatML prompt ending with `<|im_start|>assistant\n`.
    pub fn format_chatml(&self, messages: &[(&str, &str)]) -> String {
        let mut out = String::new();
        for &(role, content) in messages {
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        }
        out.push_str("<|im_start|>assistant\n");
        out
    }

    /// Decodes a sequence of token IDs back into a UTF-8 `String` (lossy only for invalid
    /// arbitrary byte sequences). Out-of-range token IDs are ignored safely.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            if let Some(piece) = self.vocab.get(tok as usize) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Returns the number of BPE tokens produced when encoding `text`.
    pub fn count_tokens(&self, text: &str) -> usize {
        self.encode(text).len()
    }

    /// Returns the total vocabulary size (base tokens + merged tokens).
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the raw byte slice associated with `token_id`, if valid.
    pub fn token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.vocab.get(token_id as usize).map(Vec::as_slice)
    }
}
