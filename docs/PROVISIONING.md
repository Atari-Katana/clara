# Provisioning CPU Embeddings (`BAAI/bge-small-en-v1.5`)

`clara-soul` disables first-chat model downloads (`download_on_first_chat = false`) and disables `hf-hub` at compile time. When no local ONNX artifact is provisioned, retrieval runs honestly in **LexicalOnly (SQLite FTS5/BM25)** mode and never labels lexical matches as semantic retrieval.

## Required Local Files

1. **ONNX Runtime shared library (`libonnxruntime.so`)**
   - Obtain an audited ONNX Runtime CPU release (v1.20+ matching `ort = 2.0.0-rc.15`, MIT License).
   - Export `ORT_DYLIB_PATH=/path/to/libonnxruntime.so`.

2. **BGE-small-en-v1.5 ONNX & Tokenizer Files**
   - Source: `https://huggingface.co/BAAI/bge-small-en-v1.5` (MIT License) or verified ONNX conversion.
   - Required directory layout:
     - `model.onnx`
     - `tokenizer.json`
     - `config.json`
     - `special_tokens_map.json`
     - `tokenizer_config.json`
     - `manifest.json` (checked by `FastEmbedProvider::from_provisioned_dir` before loading)

3. **`manifest.json` Schema**
   ```json
   {
     "model_id": "BAAI/bge-small-en-v1.5",
     "upstream_url": "https://huggingface.co/BAAI/bge-small-en-v1.5",
     "revision": "v1.5",
     "license": "MIT",
     "onnx_file": "model.onnx",
     "onnx_sha256": "<64-hex-sha256>",
     "onnx_size_bytes": 133000000,
     "tokenizer_file": "tokenizer.json",
     "tokenizer_sha256": "<64-hex-sha256>",
     "config_file": "config.json",
     "special_tokens_map_file": "special_tokens_map.json",
     "tokenizer_config_file": "tokenizer_config.json",
     "query_prefix": "Represent this sentence for searching relevant passages: ",
     "max_tokens": 512,
     "dim": 384
   }
   ```

4. **Verification**
   - `FastEmbedProvider::from_provisioned_dir` verifies SHA-256 and exact byte sizes before initializing ONNX Runtime on **CPU** (`AutoDevicePolicy::PreferCPU`), leaving the conversation GPU VRAM untouched.
   - Run `cargo run -p clara-soul -- diagnostics` to verify `embeddings_fastembed` reports `Pass`.
