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
   - Run `cargo run -p clara-soul -- diagnostics --model-dir /path/to/bge-small-en-v1.5` (or `CLARA_MODEL_DIR=/path/to/bge-small-en-v1.5 ./launch.sh diagnostics`) to verify `embeddings_fastembed` reports `Pass`.

---

# Default Local LLM & EAGLE-3 Draft Model

Both default models are ungated, Apache-2.0 licensed, and stored in Hugging Face Safetensors (`BF16`) format. Together they consume ~7.90 GiB of weights, leaving ~8+ GiB headroom under the 16 GB VRAM target (`RTX 5060 Ti 16 GB`).

| Role | Repository | License | Precision & Size | VRAM Budget |
| --- | --- | --- | --- | --- |
| Target LLM | [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | `apache-2.0` | BF16, `7.49 GiB` (`8,045,591,552` bytes, 3 shards) | `<= 16 GiB` |
| EAGLE-3 Draft | [`taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`](https://huggingface.co/taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3) | `apache-2.0` | BF16, `416.7 MiB` (`0.41 GiB`, 1 shard) | `<= 1024 MiB` (`< 1 GB`) |

## Downloading & Launching Default Models

You can download both default Hugging Face models directly with `launch.sh` using the built-in pure-Rust resumable SHA-256-verified downloader (zero Python or `huggingface_hub` required):

```bash
./launch.sh download ~/models
```

Optional environment variable `HF_TOKEN` is honored automatically if downloading private/rate-limited repos.

Or manually via Hugging Face CLI if installed:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir ~/models/Qwen3-4B-Instruct-2507
hf download taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3 --local-dir ~/models/Qwen3-4B-Instruct-2507-Eagle3
```

### Launching Directly via Pure-Rust Dreadnought (BF16 Safetensors + Tokenizer + EAGLE-3 + RotorQuant)

```bash
./launch.sh --release chat --stream \
  --llm-dir ~/models/Qwen3-4B-Instruct-2507 \
  --draft-dir ~/models/Qwen3-4B-Instruct-2507-Eagle3 \
  "Hello Clara"
```

Or run the standalone Dreadnought engine binary directly:

```bash
./launch.sh --release dreadnought \
  --model-dir ~/models/Qwen3-4B-Instruct-2507 \
  --draft-dir ~/models/Qwen3-4B-Instruct-2507-Eagle3 \
  --prompt "Hello Clara" --max-tokens 32
```

### Launching via GPU OpenAI-Compatible Server (Recommended for Low Latency on RTX 5060 Ti 16 GB)

```bash
python -m sglang.launch_server \
  --model-path ~/models/Qwen3-4B-Instruct-2507 \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path ~/models/Qwen3-4B-Instruct-2507-Eagle3 \
  --host 127.0.0.1 --port 8080

./launch.sh chat --stream --base-url http://127.0.0.1:8080/v1 "Hello Clara"
```
