//! Adapts chat requests for Mistral and chat responses for OpenAI-compatible clients.
//!
//! Mistral reasoning models (the GLM family, Magistral) emit
//! `delta.content` / `message.content` as an array of chunks:
//!
//! ```json
//! [{"type":"thinking","thinking":[{"type":"text","text":"..."}],"closed":true},
//!  {"type":"text","text":"Hello"}]
//! ```
//!
//! OpenAI-compatible clients (the AI SDK behind OpenCode) require string
//! content and reject the array form with "Invalid stream event". This module
//! flattens those arrays: `thinking` text becomes `reasoning_content` (the
//! DeepSeek convention the AI SDK maps to reasoning parts), `text` becomes
//! the plain string `content`. Everything else passes through untouched.

use std::task::Poll;

use serde_json::{Value, json};

/// The model ID Vibe uses by default.
const DEFAULT_MODEL_NAME: &str = "mistral-large-4-0";

/// Whether Vibe picks the model's own sampling for this model ID.
///
/// `mistral-large-4` and `mistral-large-4-0` set
/// `picks_own_sampling` in Vibe 3.2.5's model table, so the harness sends
/// neither `temperature` nor `top_p` for them. Matching the known-model
/// lookup, a provider prefix before the last `/` is ignored and the bare
/// name is matched case-insensitively.
fn picks_own_sampling(model: Option<&str>) -> bool {
    let Some(name) = model.and_then(|model| model.rsplit('/').next()) else {
        return false;
    };
    matches!(
        name.to_ascii_lowercase().as_str(),
        "mistral-large-4" | "mistral-large-4-0"
    )
}

/// Apply defaults, translate client fields, and set or remove request metadata.
pub fn request(body: &mut Value, metadata: Option<Value>) {
    let Some(object) = body.as_object_mut() else {
        return;
    };
    if !object.get("model").is_some_and(Value::is_string) {
        object.insert("model".into(), Value::from(DEFAULT_MODEL_NAME));
    }
    // `metadata.is_some()` marks vibe mode, where the proxy stamps Vibe's
    // metadata block. Novibe requests keep the client's sampling as given,
    // with the temperature default below.
    if metadata.is_some() && picks_own_sampling(object.get("model").and_then(Value::as_str)) {
        object.shift_remove("temperature");
        object.shift_remove("top_p");
    } else {
        object
            .entry("temperature")
            .or_insert_with(|| Value::from(1.0));
    }
    object
        .entry("reasoning_effort")
        .or_insert_with(|| Value::from("high"));
    if let Some(limit) = object.shift_remove("max_completion_tokens") {
        object.entry("max_tokens").or_insert(limit);
    }
    if let Some(metadata) = metadata {
        object.insert("metadata".into(), metadata);
    } else {
        object.shift_remove("metadata");
    }

    replay_reasoning(body);
}

/// Replay client reasoning text as native thinking chunks in assistant history.
fn replay_reasoning(body: &mut Value) {
    let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages.iter_mut().filter_map(Value::as_object_mut) {
        let reasoning_fields = [
            message.shift_remove("reasoning_content"),
            message.shift_remove("reasoning"),
        ];
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(reasoning) = reasoning_fields
            .iter()
            .flatten()
            .filter_map(Value::as_str)
            .find(|text| !text.is_empty())
        else {
            continue;
        };
        let thinking = json!({
            "type": "thinking",
            "thinking": [{"type": "text", "text": reasoning}],
        });
        let content = message.entry("content").or_insert(Value::Null);
        match content {
            Value::Array(chunks) => {
                if !chunks.iter().any(|chunk| chunk["type"] == "thinking") {
                    chunks.insert(0, thinking);
                }
            }
            Value::String(text) if !text.is_empty() => {
                *content = Value::Array(vec![thinking, json!({"type": "text", "text": text})]);
            }
            Value::Null | Value::String(_) => {
                *content = Value::Array(vec![thinking]);
            }
            _ => {}
        }
    }
}

/// Rewrite one SSE `data:` payload if it is a chunk carrying array content.
/// Returns `None` when the payload should pass through unmodified.
fn normalize_chunk_event(payload: &str) -> Option<String> {
    let mut ev: Value = serde_json::from_str(payload).ok()?;
    let mut changed = false;
    if let Some(choices) = ev.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for choice in choices {
            if let Some(delta) = choice.get_mut("delta") {
                changed |= flatten_chunks(delta);
            }
        }
    }
    if changed {
        Some(serde_json::to_string(&ev).unwrap_or_else(|_| payload.to_string()))
    } else {
        None
    }
}

/// Rewrite a non-streaming completion body in place.
pub fn completion_response(body: &mut Value) {
    if let Some(choices) = body.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for choice in choices {
            if let Some(message) = choice.get_mut("message") {
                flatten_chunks(message);
            }
        }
    }
}

/// Replace an object's array-shaped `content` with string `content` +
/// `reasoning_content`. Returns whether anything changed.
fn flatten_chunks(obj: &mut Value) -> bool {
    let Some(items) = obj.get("content").and_then(|c| c.as_array()).cloned() else {
        return false;
    };
    let mut text = String::new();
    let mut reasoning = String::new();
    for item in &items {
        match item.get("type").and_then(|t| t.as_str()) {
            Some("text") => text.push_str(item.get("text").and_then(|t| t.as_str()).unwrap_or("")),
            Some("thinking") => {
                if let Some(inner) = item.get("thinking").and_then(|t| t.as_array()) {
                    for chunk in inner {
                        reasoning
                            .push_str(chunk.get("text").and_then(|t| t.as_str()).unwrap_or(""));
                    }
                }
            }
            _ => {}
        }
    }
    let Some(map) = obj.as_object_mut() else {
        return false;
    };
    match text.is_empty() {
        true => {
            map.remove("content");
        }
        false => {
            map.insert("content".into(), Value::String(text));
        }
    }
    if !reasoning.is_empty() {
        map.insert("reasoning_content".into(), Value::String(reasoning));
    }
    true
}

/// Rewrite one SSE line: `data:` payloads carrying chunks get normalized,
/// every other line (comments, `[DONE]`, the trailing newline) is kept.
fn normalize_line(line: &str) -> String {
    let payload = match line.strip_prefix("data:") {
        Some(rest) => rest,
        None => return line.to_string(),
    };
    let trimmed = payload.trim_end_matches(['\r', '\n']);
    match normalize_chunk_event(trimmed) {
        Some(rewritten) => format!("data: {rewritten}\n"),
        None => line.to_string(),
    }
}

/// A byte-stream wrapper that rewrites complete SSE lines through
/// [`normalize_line`], buffering partial lines so chunk boundaries in the
/// underlying byte stream don't split an event.
pub struct SseNormalizer<S> {
    inner: S,
    buf: Vec<u8>,
    done: bool,
}

impl<S> SseNormalizer<S> {
    pub fn new(inner: S) -> Self {
        SseNormalizer {
            inner,
            buf: Vec::new(),
            done: false,
        }
    }
}

impl<S> futures_util::Stream for SseNormalizer<S>
where
    S: futures_util::Stream<Item = Result<bytes::Bytes, std::io::Error>> + Unpin,
{
    type Item = Result<bytes::Bytes, std::io::Error>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=pos).collect();
                let text = String::from_utf8_lossy(&line);
                return Poll::Ready(Some(Ok(bytes::Bytes::from(normalize_line(&text)))));
            }
            if self.done {
                // No trailing newline on the final line: flush it as-is.
                return if self.buf.is_empty() {
                    Poll::Ready(None)
                } else {
                    let rest = std::mem::take(&mut self.buf);
                    Poll::Ready(Some(Ok(bytes::Bytes::from(rest))))
                };
            }
            match std::pin::Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => self.buf.extend_from_slice(&bytes),
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => self.done = true,
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_transform_defaults_missing_fields_and_preserves_explicit_values() {
        let mut body = json!({"messages": []});
        let metadata = json!({"session_id": "session"});
        request(&mut body, Some(metadata.clone()));
        assert_eq!(body["model"], DEFAULT_MODEL_NAME);
        // The default model picks its own sampling since vibe 3.2.5.
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert_eq!(body["reasoning_effort"], "high");
        assert_eq!(body["metadata"], metadata);

        let mut body = json!({
            "model": "custom",
            "temperature": 0.0,
            "reasoning_effort": null,
            "metadata": {"session_id": "client"},
        });
        request(&mut body, Some(metadata.clone()));
        assert_eq!(body["model"], "custom");
        assert_eq!(body["temperature"], 0.0);
        assert!(body.get("reasoning_effort").unwrap().is_null());
        assert_eq!(body["metadata"], metadata);
    }

    #[test]
    fn vibe_mode_omits_sampling_for_models_that_pick_their_own() {
        for model in [
            "mistral-large-4",
            "mistral-large-4-0",
            "provider/Mistral-Large-4-0",
        ] {
            let mut body = json!({
                "model": model,
                "temperature": 0.5,
                "top_p": 0.9,
                "messages": [],
            });
            request(&mut body, Some(json!({})));
            assert!(body.get("temperature").is_none(), "{model}");
            assert!(body.get("top_p").is_none(), "{model}");
            assert_eq!(body["reasoning_effort"], "high");
        }

        // A lookalike suffix is a different model and keeps its sampling.
        let mut body = json!({
            "model": "mistral-large-4-2512",
            "top_p": 0.9,
            "messages": [],
        });
        request(&mut body, Some(json!({})));
        assert_eq!(body["temperature"], 1.0);
        assert_eq!(body["top_p"], 0.9);

        // Novibe requests keep the temperature default and client top_p.
        let mut body = json!({
            "model": "mistral-large-4-0",
            "top_p": 0.9,
            "messages": [],
        });
        request(&mut body, None);
        assert_eq!(body["temperature"], 1.0);
        assert_eq!(body["top_p"], 0.9);
        assert!(body.get("metadata").is_none());
    }

    #[test]
    fn request_remaps_max_completion_tokens_when_max_tokens_is_absent() {
        for (mut body, expected) in [
            (json!({"max_completion_tokens": 256}), json!(256)),
            (
                json!({"max_tokens": 128, "max_completion_tokens": 256}),
                json!(128),
            ),
            (
                json!({"max_tokens": null, "max_completion_tokens": 256}),
                Value::Null,
            ),
        ] {
            request(&mut body, Some(json!({})));

            assert_eq!(body.get("max_tokens"), Some(&expected));
            assert!(body.get("max_completion_tokens").is_none());
        }
    }

    #[test]
    fn thinking_and_text_chunks_flatten() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {"index": 0, "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}], "closed": true},
                    {"type": "text", "text": "ok"}
                ]},
                "finish_reason": serde_json::Value::Null
            }]
        })
        .to_string();
        let out = normalize_chunk_event(&payload).unwrap();
        let ev: Value = serde_json::from_str(&out).unwrap();
        let delta = &ev["choices"][0]["delta"];
        assert_eq!(delta["content"], "ok");
        assert_eq!(delta["reasoning_content"], "hmm");
    }

    #[test]
    fn stream_normalization_preserves_message_and_tool_call_indexes() {
        let calls = json!([
            {"index": 1, "id": "lookup-02", "type": "function",
             "function": {"name": "lookup", "arguments": "{\"id\":2}"}},
            {"index": 0, "id": "lookup-01", "type": "function",
             "function": {"name": "lookup", "arguments": "{\"id\":1}"}}
        ]);
        let tool_only = json!({
            "index": 0,
            "delta": {"index": 0, "tool_calls": [
                {"index": 0, "function": {"arguments": "}"}}
            ]},
            "finish_reason": null
        });
        let event = json!({"object": "chat.completion.chunk", "choices": [
            {
                "index": 1,
                "delta": {
                    "index": 2,
                    "content": [{"type": "thinking", "thinking": [
                        {"type": "text", "text": "Use both lookups."}
                    ]}],
                    "tool_calls": calls
                },
                "finish_reason": null
            },
            tool_only
        ]});
        let mut expected = event.clone();
        let delta = expected["choices"][0]["delta"].as_object_mut().unwrap();
        delta.remove("content");
        delta.insert("reasoning_content".into(), json!("Use both lookups."));

        let normalized = normalize_chunk_event(&event.to_string()).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&normalized).unwrap(),
            expected
        );

        let next_event = json!({"object": "chat.completion.chunk", "choices": [tool_only]});
        assert_eq!(normalize_chunk_event(&next_event.to_string()), None);
    }

    #[test]
    fn reasoning_only_chunk_drops_content() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"index": 0, "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "wait"}]}
            ]}}]
        })
        .to_string();
        let out = normalize_chunk_event(&payload).unwrap();
        let ev: Value = serde_json::from_str(&out).unwrap();
        let delta = &ev["choices"][0]["delta"];
        assert!(delta.get("content").is_none());
        assert_eq!(delta["reasoning_content"], "wait");
    }

    #[test]
    fn string_content_passes_through_unmodified() {
        let payload = json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": serde_json::Value::Null}]
        })
        .to_string();
        assert_eq!(normalize_chunk_event(&payload), None);
    }

    #[test]
    fn non_chunk_payloads_pass_through() {
        assert_eq!(normalize_chunk_event("[DONE]"), None);
        assert_eq!(normalize_chunk_event("not json"), None);
        let usage_only =
            json!({"object": "chat.completion.chunk", "choices": [], "usage": {}}).to_string();
        assert_eq!(normalize_chunk_event(&usage_only), None);
    }

    #[test]
    fn sse_lines_are_rewritten_in_place() {
        let line = "data: {\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"x\"}]}}]}\n";
        let out = normalize_line(line);
        assert!(out.starts_with("data: "));
        assert!(out.contains("\"content\":\"x\""));
        assert!(out.ends_with('\n'));
        // Non-data lines survive verbatim.
        assert_eq!(normalize_line(": keep-alive\n"), ": keep-alive\n");
        assert_eq!(normalize_line("data: [DONE]\n"), "data: [DONE]\n");
    }

    #[test]
    fn completion_message_content_flattens() {
        let mut body = json!({
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "deep"}]},
                {"type": "text", "text": "answer"}
            ]}, "finish_reason": "stop"}]
        });
        completion_response(&mut body);
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "answer");
        assert_eq!(message["reasoning_content"], "deep");
    }

    #[test]
    fn follow_up_request_replays_reasoning_from_a_completion() {
        let assistant = json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "Use both lookups."}]}
            ],
            "tool_calls": [
                {"id": "lookup-01", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"id\":1}"}},
                {"id": "lookup-02", "type": "function",
                 "function": {"name": "lookup", "arguments": "{\"id\":2}"}}
            ]
        });
        let mut completion = json!({"choices": [{"message": assistant}]});
        completion_response(&mut completion);
        let mut body = json!({
            "model": "zai-glm-5-3-flash",
            "messages": [
                {"role": "user", "content": "Find and compare the two records."},
                completion["choices"][0]["message"],
                {"role": "tool", "tool_call_id": "lookup-02", "content": "record 2"},
                {"role": "tool", "tool_call_id": "lookup-01", "content": "record 1"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "sort-recs", "type": "function",
                     "function": {"name": "sort", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "sort-recs", "content": "records sorted"},
                {"role": "assistant", "content": "Record 1 comes first.", "reasoning": "Compare order."},
                {"role": "user", "content": "What about record 2?"}
            ]
        });
        let mut expected = body.clone();
        expected["messages"][1] = assistant;
        expected["messages"][6] = json!({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": [{"type": "text", "text": "Compare order."}]},
                {"type": "text", "text": "Record 1 comes first."}
            ]
        });

        replay_reasoning(&mut body);
        assert_eq!(body, expected);
    }

    #[test]
    fn reasoning_alias_replays_on_a_tool_call_without_answer_text() {
        let tool_calls = json!([{
            "id": "lookup-1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        }]);
        for content in [None, Some(Value::Null), Some(json!(""))] {
            let mut message = json!({
                "role": "assistant",
                "reasoning": "  look it up\n",
                "tool_calls": tool_calls
            });
            if let Some(content) = content {
                message["content"] = content;
            }
            let mut body = json!({"messages": [message]});

            replay_reasoning(&mut body);
            assert_eq!(
                body["messages"][0],
                json!({
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": "  look it up\n"}]}
                    ],
                    "tool_calls": tool_calls
                })
            );
        }
    }

    #[test]
    fn reasoning_content_takes_precedence_over_the_alias_when_nonempty() {
        for (reasoning_content, expected) in [
            (json!("primary"), "primary"),
            (json!(""), "alternate"),
            (Value::Null, "alternate"),
            (json!({"text": "invalid"}), "alternate"),
        ] {
            let mut body = json!({"messages": [{
                "role": "assistant",
                "content": "answer",
                "reasoning_content": reasoning_content,
                "reasoning": "alternate"
            }]});

            replay_reasoning(&mut body);
            assert_eq!(
                body["messages"][0],
                json!({
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": [{"type": "text", "text": expected}]},
                        {"type": "text", "text": "answer"}
                    ]
                })
            );
        }
    }

    #[test]
    fn request_normalization_preserves_native_content_chunks() {
        let native = json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "native"}], "signature": "sig"},
            {"type": "text", "text": "answer"}
        ]);
        let text = json!({"type": "text", "text": "already chunked"});
        let mut body = json!({"messages": [
            {"role": "assistant", "content": native, "reasoning_content": "native"},
            {"role": "assistant", "content": [text], "reasoning": "replayed"}
        ]});

        replay_reasoning(&mut body);
        assert_eq!(
            body["messages"],
            json!([
                {"role": "assistant", "content": native},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": [{"type": "text", "text": "replayed"}]},
                    text
                ]}
            ])
        );
    }

    #[test]
    fn request_normalization_drops_unusable_reasoning_fields() {
        let mut body = json!({"messages": [
            {"role": "assistant", "content": "answer", "reasoning_content": "", "reasoning": false},
            {"role": "user", "content": "question", "reasoning_content": "ignored"},
            {"role": "system", "content": "instructions", "reasoning": "ignored"},
            {"role": "assistant", "content": null}
        ]});

        replay_reasoning(&mut body);
        assert_eq!(
            body["messages"],
            json!([
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "question"},
                {"role": "system", "content": "instructions"},
                {"role": "assistant", "content": null}
            ])
        );
    }
}
