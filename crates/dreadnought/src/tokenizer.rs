//! Pure-Rust byte-level Byte Pair Encoding (BPE) tokenizer with zero external dependencies.

use std::collections::HashMap;

/// Pure-Rust byte-level BPE tokenizer supporting lossless UTF-8 round-tripping via
/// 256-byte fallback plus an ordered merge table.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    base_vocab: usize,
    vocab: Vec<Vec<u8>>,
    merge_ranks: HashMap<(u32, u32), (usize, u32)>,
}

impl BpeTokenizer {
    /// Builds a [`BpeTokenizer`] from `base_vocab` byte/base tokens and an ordered list of
    /// `(left, right)` byte-sequence merges.
    pub fn from_merges(base_vocab: usize, merges: Vec<(Vec<u8>, Vec<u8>)>) -> Self {
        let base_vocab = base_vocab.max(1);
        let mut vocab = Vec::with_capacity(base_vocab + merges.len());
        let mut token_to_id: HashMap<Vec<u8>, u32> = HashMap::with_capacity(base_vocab + merges.len());

        for i in 0..base_vocab {
            if i < 256 {
                let bytes = vec![i as u8];
                token_to_id.insert(bytes.clone(), i as u32);
                vocab.push(bytes);
            } else {
                vocab.push(Vec::new());
            }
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

    /// Encodes `text` into a sequence of BPE token IDs.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = text
            .as_bytes()
            .iter()
            .map(|&b| {
                if self.base_vocab >= 256 {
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
                    if best.map_or(true, |(best_rank, _, _)| rank < best_rank) {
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

#[cfg(test)]
mod tests {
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
}
