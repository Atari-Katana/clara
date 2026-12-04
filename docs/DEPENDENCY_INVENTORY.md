# Clara's Soul + Dreadnought Dependency & License Inventory

## 1. Dreadnought Inference Core (100% Pure Rust, `std`-only)

| Crate | Version | License | Native / Build-time Deps |
| --- | --- | --- | --- |
| `dreadnought` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`, including `tokenizer` BPE & `safetensors` F32/F16 codec) |
| `dreadnought-core` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |
| `dreadnought-rotorquant` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |
| `dreadnought-spec` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |

With `dreadnought` built with `--no-default-features`, the baseline autoregressive engine (plus pure-Rust `BpeTokenizer` and `safetensors` parser/writer) compiles with **zero external crates and zero native C/C++ code**.

---

## 2. `clara-soul` Direct Dependencies & Native Cores

| Function | Crate | Version | License | Native Core / Notes |
| --- | --- | --- | --- | --- |
| Async runtime | `tokio` | 1.54.1 | MIT | Pure Rust (`rt-multi-thread`, `sync`, `time`, `macros`, `fs`, `net`, `io-util`) |
| Authoritative storage & FTS5 | `rusqlite` (`bundled`) | 0.43.0 | MIT wrapper; **SQLite Public Domain** | Bundles **SQLite C** (`libsqlite3-sys` 0.40.0) compiled via `cc` with FTS5 |
| Vector retrieval | `usearch` | 2.26.6 | Apache-2.0 | Wraps **USearch C++** + **numkong** C SIMD kernels via `cxx` |
| Neural embeddings (local ONNX) | `fastembed` (`onnx`, `ort-load-dynamic`, `fancy-regex`) | 7.8.0 | Apache-2.0 | Loads **ONNX Runtime (`libonnxruntime.so`)** dynamically on CPU when provisioned (`ORT_DYLIB_PATH`); zero remote Hub fetches compiled in |
| HTTP streaming & embeddings | `reqwest` (`json`, `stream`, `native-tls`) + `futures-util` | 0.13 / 0.3 | MIT OR Apache-2.0 | Live SSE/NDJSON inference (`OpenAiCompatibleSseBackend`) and HTTP neural embeddings (`HttpEmbeddingProvider`); uses system `native-tls` |
| Structure-aware chunking | `text-splitter` (`markdown`) | 0.33.6 | MIT | Pure Rust (`pulldown-cmark` MIT) |
| Compression | `lz4_flex` | 0.14.2 | MIT | Pure Rust (no unsafe by default) |
| Directory watcher | `notify` / `notify-debouncer-mini` | 9.0.0 / 0.8.0 | CC0-1.0 / MIT OR Apache-2.0 | Linux `inotify` syscalls |
| PDF extraction | `lopdf` | 0.47.0 | MIT | Pure Rust |
| DOCX extraction | `docx-rs` | 0.4.22 | MIT | Pure Rust |
| Spreadsheet extraction | `calamine` | 0.39.0 | MIT | Pure Rust |
| HTML extraction | `quick-xml` | 0.41 | MIT | Pure Rust; local-only HTML parsing (strips `<script>`/`<style>`/`<noscript>`, decodes entities, zero remote fetches) |
| ODT extraction | `zip` (`deflate`) + `quick-xml` | 8.6 / 0.41 | MIT | Pure Rust; reads `content.xml` with entry-count, decompressed-byte, and 100:1 zip-bomb ratio guards |
| Serialization / config | `serde`, `serde_json`, `toml` | 1.0.229 / 1.0.154 / 1.2.3 | MIT OR Apache-2.0 | Pure Rust |
| Integrity hashing | `sha2` | 0.11.3 | MIT OR Apache-2.0 | Pure Rust |

### Note on `xberg` vs. `lopdf` + `docx-rs` + `calamine` + `quick-xml` + `zip`
- `xberg` v1.5.5 declares `rust-version = "1.99"`, whereas the active workspace toolchain is `rustc 1.94.1`.
- Rather than forcing `--ignore-rust-version` or upgrading unrelated toolchains, `clara-soul` implements the same `library` extractor interface using MIT-licensed `lopdf 0.47`, `docx-rs 0.4`, `calamine 0.39`, `quick-xml 0.41`, and `zip 8.6`.
- HTML (`.html`, `.htm`) and ODT (`.odt`) are now **supported** with local-only parsing and zip-bomb / decompression ratio guards, while scanned/image-only PDF OCR remains explicitly **unsupported** (`needs_ocr`).

---

## 3. Format Capability Matrix

| Format | Supported | Extractor | Locators & Limitations |
| --- | --- | --- | --- |
| TXT / LOG / CSV / TOML / JSON / RS | Yes | Strict UTF-8 | `TextRange` (`line_start`, `line_end`, `byte_start`, `byte_end`); rejects binary/zip/PDF bytes |
| Markdown (`.md`) | Yes | Strict UTF-8 + `MarkdownSplitter` | Preserves headings/code fences; `TextRange` locators |
| PDF (text-bearing) | Yes | `lopdf 0.47` | Page-level `PdfPage` locators; rejects encrypted PDFs (`encrypted_or_corrupt`) |
| PDF (scanned / image-only OCR) | No | None | Labeled `needs_ocr`; no unverified OCR binary bundled |
| DOCX | Yes | `docx-rs 0.4` | Headings, paragraphs, and table cell labels (`DocxLocation`) |
| XLSX / XLSM / ODS | Yes | `calamine 0.39` | Sheet rows preserving column headers (`SpreadsheetRange`) |
| HTML (`.html` / `.htm`) | Yes | `quick-xml 0.41` (local-only) | `HtmlSection` locators (`heading`, `section_index`, `element`); strips `<script>`/`<style>`/`<noscript>`, decodes entities, performs zero remote fetches |
| ODT (`.odt`) | Yes | `zip 8.6` + `quick-xml 0.41` | `OdtParagraph` locators (`heading`, `paragraph_index`, `table_cell`); enforces entry-count, size, and 100:1 zip-bomb ratio limits |
