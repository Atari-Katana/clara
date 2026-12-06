//! Pure-Rust byte-level Byte Pair Encoding (BPE) tokenizer with zero external dependencies,
//! supporting both built-in byte fallback and Hugging Face `tokenizer.json` BPE checkpoints.

mod bpe;
mod hf_loader;

pub use bpe::BpeTokenizer;

#[cfg(test)]
mod tests;
