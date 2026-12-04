# Clara's Soul + Dreadnought Dependency & License Inventory

## 1. Dreadnought Inference Core (100% Pure Rust, `std`-only)

| Crate | Version | License | Native / Build-time Deps |
| --- | --- | --- | --- |
| `dreadnought` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |
| `dreadnought-core` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |
| `dreadnought-rotorquant` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |
| `dreadnought-spec` | 0.1.0 | MIT OR Apache-2.0 | None (pure Rust `std`) |

With `dreadnought` built with `--no-default-features`, the baseline autoregressive engine compiles with **zero external crates and zero native C/C++ code**.

---

## 2. `clara-soul` Direct Dependencies & Native Cores

| Function | Crate | Version | License | Native Core / Notes |
| --- | --- | --- | --- | --- |
| Async runtime | `tokio` | 1.54.1 | MIT | Pure Rust |
| Authoritative storage & FTS5 | `rusqlite` (`bundled`) | 0.43.0 | MIT wrapper; **SQLite Public Domain** | Bundles **SQLite C** (`libsqlite3-sys` 0.40.0) compiled via `cc` with FTS5 |
| Vector retrieval | `usearch` | 2.26.6 | Apache-2.0 | Wraps **USearch C++** + **numkong** C SIMD kernels via `cxx` |
| Neural embeddings | `fastembed` (`onnx`, `ort-load-dynamic`, `fancy-regex`) | 7.8.0 | Apache-2.0 | Loads **ONNX Runtime (`libonnxruntime.so`)** dynamically on CPU when provisioned (`ORT_DYLIB_PATH`); zero remote Hub fetches compiled in |
| Structure-aware chunking | `text-splitter` (`markdown`) | 0.33.6 | MIT | Pure Rust (`pulldown-cmark` MIT) |
| Compression | `lz4_flex` | 0.14.2 | MIT | Pure Rust (no unsafe by default) |
| Directory watcher | `notify` / `notify-debouncer-mini` | 9.0.0 / 0.8.0 | CC0-1.0 / MIT OR Apache-2.0 | Linux `inotify` syscalls |
| PDF extraction | `lopdf` | 0.47.0 | MIT | Pure Rust |
| DOCX extraction | `docx-rs` | 0.4.22 | MIT | Pure Rust |
| Spreadsheet extraction | `calamine` | 0.39.0 | MIT | Pure Rust |
| Serialization / config | `serde`, `serde_json`, `toml` | 1.0.229 / 1.0.154 / 1.2.3 | MIT OR Apache-2.0 | Pure Rust |
| Integrity hashing | `sha2` | 0.11.3 | MIT OR Apache-2.0 | Pure Rust |

### Note on `xberg` vs. `lopdf` + `docx-rs` + `calamine`
- `xberg` v1.5.5 declares `rust-version = "1.99"`, whereas the active workspace toolchain is `rustc 1.94.1`.
- Rather than forcing `--ignore-rust-version` or upgrading unrelated toolchains, `clara-soul` implements the same `library` extractor interface using MIT-licensed `lopdf 0.47`, `docx-rs 0.4`, and `calamine 0.39`.
- Consequently, HTML and ODT are explicitly marked **unsupported** in `format_capability_matrix()`.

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
| HTML / ODT | No | None | Explicitly unadvertised in this build |
