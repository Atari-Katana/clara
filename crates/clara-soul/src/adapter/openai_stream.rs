use std::sync::atomic::Ordering;
use std::time::Instant;

use futures_util::StreamExt;
use serde_json::Value;
use tracing::Instrument;

use crate::memory::estimate_tokens;

use super::openai::OpenAiCompatibleSseBackend;
use super::sse::SseUtf8Decoder;
use super::{
    wire_role, AdapterError, InferenceBackend, InferenceRequest, InferenceResponse, SoulEventKind,
};

struct StreamParseState {
    t0: Instant,
    ttft_ms: Option<f64>,
    text: String,
    reasoning: String,
    exact_usage: Option<(usize, usize)>,
    saw_stream_end: bool,
    saw_clean_finish: bool,
    saw_tool_call: bool,
}

impl StreamParseState {
    fn mark_first_token(&mut self) {
        if self.ttft_ms.is_none() {
            self.ttft_ms = Some(self.t0.elapsed().as_secs_f64() * 1000.0);
        }
    }
}

impl OpenAiCompatibleSseBackend {
    fn request_has_tool_context(req: &InferenceRequest) -> bool {
        req.messages.iter().any(|m| {
            m.role == "tool"
                || m.content.contains("[tool_call ")
                || m.content.contains("[tool_result ")
        })
    }

    async fn execute_streaming_request(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        let endpoint = self.config.endpoint_url();
        let is_ollama_native = endpoint.ends_with("/api/chat");
        let messages_json: Vec<Value> = req
            .messages
            .iter()
            .map(|m| serde_json::json!({ "role": wire_role(&m.role), "content": m.content }))
            .collect();

        let body = if is_ollama_native {
            serde_json::json!({
                "model": self.config.model,
                "messages": messages_json,
                "stream": true,
                "options": {
                    "num_predict": req.max_new_tokens,
                    "temperature": req.temperature,
                }
            })
        } else {
            serde_json::json!({
                "model": self.config.model,
                "messages": messages_json,
                "max_tokens": req.max_new_tokens,
                "temperature": req.temperature,
                "stream": true,
                "stream_options": { "include_usage": true },
            })
        };

        let retries_allowed = if Self::request_has_tool_context(req) {
            0
        } else {
            self.config.max_retries
        };

        let t0 = Instant::now();
        let mut attempt = 0usize;
        let response = loop {
            if req.cancellation.is_cancelled() {
                return Err(AdapterError::Cancelled);
            }
            self.requests_sent.fetch_add(1, Ordering::SeqCst);

            let mut http_req = self
                .client
                .post(&endpoint)
                .header(
                    "Accept",
                    "text/event-stream, application/x-ndjson, application/json",
                )
                .json(&body);
            if let Some(ref key) = self.config.api_key {
                if !key.trim().is_empty() {
                    http_req = http_req.bearer_auth(key.trim());
                }
            }

            let send_res = tokio::select! {
                biased;
                _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                res = http_req.send() => res,
            };

            match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        break resp;
                    }
                    let err_body = tokio::select! {
                        biased;
                        _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                        text = resp.text() => text.unwrap_or_default(),
                    };
                    let truncated: String = err_body.chars().take(512).collect();
                    if status.is_server_error() && attempt < retries_allowed {
                        attempt += 1;
                        continue;
                    }
                    return Err(AdapterError::BackendFailure(format!(
                        "HTTP {status}: {truncated}"
                    )));
                }
                Err(err) => {
                    if attempt < retries_allowed {
                        attempt += 1;
                        continue;
                    }
                    return Err(AdapterError::BackendFailure(format!(
                        "HTTP request failed: {err}"
                    )));
                }
            }
        };

        // Once streaming begins, zero automatic retries are permitted under any circumstance
        // (particularly after side-effecting tool_calls deltas).
        let mut state = StreamParseState {
            t0,
            ttft_ms: None,
            text: String::new(),
            reasoning: String::new(),
            exact_usage: None,
            saw_stream_end: false,
            saw_clean_finish: false,
            saw_tool_call: false,
        };
        let is_json_response = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
        let mut decoder = SseUtf8Decoder::default();
        let mut byte_stream = response.bytes_stream();

        loop {
            let next_chunk = tokio::select! {
                biased;
                _ = req.cancellation.cancelled() => return Err(AdapterError::Cancelled),
                chunk = byte_stream.next() => chunk,
            };

            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.map_err(|e| {
                AdapterError::BackendFailure(format!("HTTP stream interrupted: {e}"))
            })?;

            let frames = if is_json_response {
                decoder.push_json_bytes(&chunk)?
            } else {
                decoder.push_sse_or_ndjson_bytes(&chunk)?
            };
            for frame in frames {
                if req.cancellation.is_cancelled() {
                    return Err(AdapterError::Cancelled);
                }
                Self::process_payload_frame(&frame, &mut state, on_event)?;
                if state.saw_stream_end {
                    break;
                }
            }
            if state.saw_stream_end {
                break;
            }
        }

        if req.cancellation.is_cancelled() {
            return Err(AdapterError::Cancelled);
        }

        if !state.saw_stream_end {
            let tail_frames = decoder.finish()?;
            for frame in tail_frames {
                Self::process_payload_frame(&frame, &mut state, on_event)?;
                if state.saw_stream_end {
                    break;
                }
            }
        }

        // If the stream emitted a tool_call fragment and dropped before a clean finish/done marker,
        // surface BackendFailure explicitly (with zero automatic retries).
        if state.saw_tool_call && !state.saw_clean_finish {
            return Err(AdapterError::BackendFailure(
                "stream ended mid-tool-call without completion marker (zero retries enforced)"
                    .into(),
            ));
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = state.ttft_ms.unwrap_or(total_ms);
        let (prompt_tokens, completion_tokens, exact_token_counts) = match state.exact_usage {
            Some((p, c)) => (p, c, true),
            None => {
                let est_prompt = req
                    .messages
                    .iter()
                    .map(|m| estimate_tokens(&m.role) + estimate_tokens(&m.content))
                    .sum();
                let est_comp = estimate_tokens(&state.text);
                (est_prompt, est_comp, false)
            }
        };

        on_event(SoulEventKind::Usage {
            prompt_tokens,
            completion_tokens,
            exact: exact_token_counts,
        });

        Ok(InferenceResponse {
            backend: self.backend_name().to_string(),
            text: state.text,
            reasoning_meta: if state.reasoning.is_empty() {
                None
            } else {
                Some(state.reasoning)
            },
            token_ids: Vec::new(),
            prompt_tokens,
            completion_tokens,
            exact_token_counts,
            ttft_ms,
            total_ms,
            kv_compression_ratio: None,
            prefix_cache_hits: 0,
            draft_acceptance_rate: None,
        })
    }

    fn process_payload_frame(
        frame: &str,
        state: &mut StreamParseState,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<(), AdapterError> {
        let trimmed = frame.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed == "[DONE]" {
            state.saw_stream_end = true;
            state.saw_clean_finish = true;
            return Ok(());
        }

        let v: Value = serde_json::from_str(trimmed).map_err(|e| {
            AdapterError::BackendFailure(format!("invalid JSON chunk in SSE stream: {e}"))
        })?;

        if let Some(err) = v.get("error") {
            if !err.is_null() {
                return Err(AdapterError::BackendFailure(format!(
                    "upstream model error: {err}"
                )));
            }
        }

        // 1. Capture exact usage token counts (OpenAI / llama.cpp `usage` or Ollama `eval_count`).
        if let Some(usage) = v.get("usage").and_then(Value::as_object) {
            if let (Some(p), Some(c)) = (
                usage.get("prompt_tokens").and_then(Value::as_u64),
                usage.get("completion_tokens").and_then(Value::as_u64),
            ) {
                state.exact_usage = Some((p as usize, c as usize));
            }
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            state.saw_stream_end = true;
            state.saw_clean_finish = true;
            if let (Some(p), Some(c)) = (
                v.get("prompt_eval_count").and_then(Value::as_u64),
                v.get("eval_count").and_then(Value::as_u64),
            ) {
                state.exact_usage = Some((p as usize, c as usize));
            }
        }

        // 2. OpenAI / llama.cpp `choices[0].delta` (or non-streaming `choices[0].message`).
        if let Some(choice0) = v.get("choices").and_then(Value::as_array).and_then(|a| a.first())
        {
            if let Some(finish) = choice0.get("finish_reason").and_then(Value::as_str) {
                if !finish.is_empty() {
                    state.saw_clean_finish = true;
                }
            }
            if let Some(container) = choice0.get("delta").or_else(|| choice0.get("message")) {
                Self::extract_message_fields(container, state, on_event);
            }
            return Ok(());
        }

        // 3. Ollama `/api/chat` (`message`) or `/api/generate` (`response` + `thinking`).
        if let Some(msg) = v.get("message") {
            Self::extract_message_fields(msg, state, on_event);
        } else {
            Self::extract_message_fields(&v, state, on_event);
            if let Some(resp_text) = v.get("response").and_then(Value::as_str) {
                if !resp_text.is_empty() {
                    state.mark_first_token();
                    state.text.push_str(resp_text);
                    on_event(SoulEventKind::TextDelta(resp_text.to_string()));
                }
            }
        }

        Ok(())
    }

    fn extract_message_fields(
        obj: &Value,
        state: &mut StreamParseState,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) {
        if let Some(reasoning) = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .or_else(|| obj.get("thinking"))
            .and_then(Value::as_str)
        {
            if !reasoning.is_empty() {
                state.mark_first_token();
                state.reasoning.push_str(reasoning);
                on_event(SoulEventKind::ReasoningMeta(reasoning.to_string()));
            }
        }

        if let Some(content) = obj.get("content").and_then(Value::as_str) {
            if !content.is_empty() {
                state.mark_first_token();
                state.text.push_str(content);
                on_event(SoulEventKind::TextDelta(content.to_string()));
            }
        }

        if let Some(tool_calls) = obj.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_calls {
                state.mark_first_token();
                state.saw_tool_call = true;
                on_event(SoulEventKind::ToolCallFragment(tc.to_string()));
            }
        }
    }
}

impl InferenceBackend for OpenAiCompatibleSseBackend {
    fn backend_name(&self) -> &'static str {
        "OpenAiCompatibleSse"
    }

    fn context_window(&self) -> usize {
        self.config.context_window
    }

    fn count_tokens(&self, _text: &str) -> Option<usize> {
        None
    }

    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResponse, AdapterError> {
        self.infer_streaming(req, &mut |_| {})
    }

    fn infer_streaming(
        &self,
        req: &InferenceRequest,
        on_event: &mut (dyn FnMut(SoulEventKind) + Send),
    ) -> Result<InferenceResponse, AdapterError> {
        let span = tracing::info_span!(
            target: "clara_soul::adapter",
            "adapter.openai_sse_infer",
            backend = "OpenAiCompatibleSse"
        );
        self.run_blocking(self.execute_streaming_request(req, on_event).instrument(span))
    }
}
