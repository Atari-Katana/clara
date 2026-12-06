use serde_json::Value;

use super::AdapterError;

/// Stateful decoder handling partial multi-byte UTF-8 sequences and split SSE / NDJSON frames.
#[derive(Debug, Default)]
pub struct SseUtf8Decoder {
    utf8_buf: Vec<u8>,
    line_buf: String,
    saw_sse_syntax: bool,
    saw_non_ws_bytes: bool,
    saw_valid_frame: bool,
}

impl SseUtf8Decoder {
    fn decode_utf8_chunk(&mut self, chunk: &[u8]) -> Result<(), AdapterError> {
        self.utf8_buf.extend_from_slice(chunk);
        let valid_up_to = match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => s.len(),
            Err(e) => {
                if e.error_len().is_some() {
                    return Err(AdapterError::BackendFailure(
                        "invalid UTF-8 sequence in stream".into(),
                    ));
                }
                e.valid_up_to()
            }
        };

        if valid_up_to > 0 {
            let valid_str = std::str::from_utf8(&self.utf8_buf[..valid_up_to])
                .map_err(|e| AdapterError::BackendFailure(e.to_string()))?;
            if valid_str.chars().any(|c| !c.is_whitespace()) {
                self.saw_non_ws_bytes = true;
            }
            self.line_buf.push_str(valid_str);
            self.utf8_buf.drain(..valid_up_to);
        }
        Ok(())
    }

    fn next_sse_delimiter(buf: &str) -> Option<(usize, usize)> {
        let lf = buf.find("\n\n").map(|pos| (pos, 2));
        let crlf = buf.find("\r\n\r\n").map(|pos| (pos, 4));
        match (lf, crlf) {
            (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn extract_sse_block(block: &str) -> Option<String> {
        let mut data_lines = Vec::new();
        for line in block.lines() {
            if let Some(rest) = line.strip_prefix("data:") {
                data_lines.push(rest.trim_start());
            }
        }
        if data_lines.is_empty() {
            None
        } else {
            Some(data_lines.join("\n"))
        }
    }

    /// Feeds raw HTTP chunk bytes and extracts completed SSE `data:` frames.
    pub fn push_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.decode_utf8_chunk(chunk)?;

        let mut frames = Vec::new();
        while let Some((pos, delim_len)) = Self::next_sse_delimiter(&self.line_buf) {
            let block: String = self.line_buf.drain(..pos + delim_len).collect();
            if let Some(data) = Self::extract_sse_block(&block) {
                frames.push(data);
            }
        }
        Ok(frames)
    }

    /// Feeds raw HTTP chunk bytes from an `application/json` response, buffering until `finish()`.
    pub fn push_json_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.decode_utf8_chunk(chunk)?;
        Ok(Vec::new())
    }

    /// Feeds raw HTTP chunk bytes and extracts completed SSE `data:` frames or Ollama NDJSON lines.
    pub fn push_sse_or_ndjson_bytes(&mut self, chunk: &[u8]) -> Result<Vec<String>, AdapterError> {
        self.decode_utf8_chunk(chunk)?;

        let mut frames = Vec::new();
        loop {
            let trimmed = self.line_buf.trim_start_matches(['\r', '\n']);
            if trimmed.len() < self.line_buf.len() {
                let trim_offset = self.line_buf.len() - trimmed.len();
                self.line_buf.drain(..trim_offset);
            }
            if self.line_buf.is_empty() {
                break;
            }

            if !self.saw_sse_syntax && self.line_buf.starts_with('{') {
                if let Some(nl) = self.line_buf.find('\n') {
                    let candidate = self.line_buf[..nl].trim();
                    // Only emit as an NDJSON line if the prefix up to '\n' is complete JSON;
                    // otherwise keep buffering so pretty-printed multi-line JSON parses on finish().
                    if serde_json::from_str::<Value>(candidate).is_ok() {
                        let line: String = self.line_buf.drain(..nl + 1).collect();
                        let json_line = line.trim();
                        if !json_line.is_empty() {
                            self.saw_valid_frame = true;
                            frames.push(json_line.to_string());
                        }
                        continue;
                    }
                }
                break;
            }

            if self.line_buf.starts_with("data:")
                || self.line_buf.starts_with("event:")
                || self.line_buf.starts_with("id:")
                || self.line_buf.starts_with("retry:")
                || self.line_buf.starts_with(':')
            {
                self.saw_sse_syntax = true;
            }

            if let Some((pos, delim_len)) = Self::next_sse_delimiter(&self.line_buf) {
                self.saw_sse_syntax = true;
                let block: String = self.line_buf.drain(..pos + delim_len).collect();
                if let Some(data) = Self::extract_sse_block(&block) {
                    self.saw_valid_frame = true;
                    frames.push(data);
                }
            } else {
                break;
            }
        }
        Ok(frames)
    }

    /// Flushes any remaining complete frame/line at EOF and rejects truncated trailing UTF-8.
    pub fn finish(&mut self) -> Result<Vec<String>, AdapterError> {
        if !self.utf8_buf.is_empty() {
            return Err(AdapterError::BackendFailure(
                "incomplete UTF-8 sequence at end of stream".into(),
            ));
        }
        let mut frames = Vec::new();
        let rem = self.line_buf.trim().to_string();
        self.line_buf.clear();
        if rem.is_empty() {
            if self.saw_non_ws_bytes && !self.saw_valid_frame {
                return Err(AdapterError::BackendFailure(
                    "HTTP 200 response body contained no valid SSE or JSON frames".into(),
                ));
            }
            return Ok(frames);
        }
        if let Some(data) = Self::extract_sse_block(&rem) {
            self.saw_valid_frame = true;
            frames.push(data);
        } else if !self.saw_sse_syntax && rem.starts_with('{') {
            self.saw_valid_frame = true;
            frames.push(rem);
        } else if self.saw_non_ws_bytes && !self.saw_valid_frame {
            return Err(AdapterError::BackendFailure(
                "HTTP 200 response body contained non-SSE/non-JSON content".into(),
            ));
        }
        Ok(frames)
    }

    pub fn has_pending_bytes(&self) -> bool {
        !self.utf8_buf.is_empty() || !self.line_buf.is_empty()
    }
}

/// Drains the longest valid UTF-8 prefix from `buf`, keeping any incomplete multi-byte trailing
/// sequence buffered for the next token while replacing invalid byte sequences with U+FFFD.
pub(super) fn drain_valid_utf8_prefix(buf: &mut Vec<u8>) -> String {
    match std::str::from_utf8(buf) {
        Ok(s) => {
            let out = s.to_owned();
            buf.clear();
            out
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            let mut out = if valid_up_to > 0 {
                let s = std::str::from_utf8(&buf[..valid_up_to])
                    .expect("valid_up_to guarantees valid UTF-8")
                    .to_owned();
                buf.drain(..valid_up_to);
                s
            } else {
                String::new()
            };
            if let Some(err_len) = e.error_len() {
                let drain_len = err_len.min(buf.len());
                buf.drain(..drain_len);
                out.push('\u{FFFD}');
                if !buf.is_empty() {
                    out.push_str(&drain_valid_utf8_prefix(buf));
                }
            }
            out
        }
    }
}
