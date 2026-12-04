use std::io::{self, Write};

use serde::Serialize;
use serde_json::{Map, Serializer, Value, ser::Formatter};

// Vibe 3.2.0's mistralai 3.5.0 field order, plus fields documented by Mistral.
// The proxy consumes prompt_cache_key for session affinity before encoding.
const REQUEST_FIELDS: &[&str] = &[
    "model",
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "stream",
    "stop",
    "random_seed",
    "metadata",
    "response_format",
    "tools",
    "tool_choice",
    "presence_penalty",
    "frequency_penalty",
    "min_tokens",
    "repetition_penalty",
    "top_k",
    "logprobs",
    "top_logprobs",
    "prompt_logprobs",
    "top_prompt_logprobs",
    "n",
    "prediction",
    "parallel_tool_calls",
    "reasoning_effort",
    "prompt_mode",
    "guardrails",
    "service_tier",
    "safe_prompt",
    "watermarking",
];

pub fn encode(body: &mut Value) -> serde_json::Result<Vec<u8>> {
    if let Some(object) = body.as_object_mut() {
        object.retain(|key, _| REQUEST_FIELDS.contains(&key.as_str()));
        object
            .entry("temperature")
            .or_insert_with(|| Value::from(1.0));
        object
            .entry("reasoning_effort")
            .or_insert_with(|| Value::from("high"));
    }
    order_fields(body, REQUEST_FIELDS);
    for message in array_field(body, "messages") {
        order_message(message);
    }
    for tool in array_field(body, "tools") {
        order_tool(tool);
    }
    for guardrail in array_field(body, "guardrails") {
        order_guardrail(guardrail);
    }
    if let Some(format) = body.get_mut("response_format") {
        order_fields(format, &["type", "json_schema"]);
        order_field(
            format,
            "json_schema",
            &["name", "schema", "description", "strict"],
        );
    }
    if let Some(choice) = body.get_mut("tool_choice") {
        order_fields(choice, &["function", "type"]);
        order_field(choice, "function", &["name"]);
    }
    order_field(body, "prediction", &["type", "content"]);

    let mut bytes = Vec::new();
    body.serialize(&mut Serializer::with_formatter(&mut bytes, AsciiJson))?;
    Ok(bytes)
}

fn order_message(message: &mut Value) {
    let fields: &[&str] = match message.get("role").and_then(Value::as_str) {
        Some("assistant") => &["role", "content", "tool_calls", "prefix"],
        Some("tool") => &["content", "role", "tool_call_id", "name"],
        Some("system" | "user") => &["content", "role"],
        _ => return,
    };
    order_fields(message, fields);
    for chunk in array_field(message, "content") {
        order_chunk(chunk);
    }
    for call in array_field(message, "tool_calls") {
        order_fields(call, &["function", "id", "type", "index"]);
        order_field(call, "function", &["name", "arguments"]);
    }
}

fn order_chunk(chunk: &mut Value) {
    let fields: &[&str] = match chunk.get("type").and_then(Value::as_str) {
        Some("text") => &["text", "type"],
        Some("thinking") => {
            for part in array_field(chunk, "thinking") {
                order_chunk(part);
            }
            &["thinking", "type", "signature", "closed"]
        }
        Some("image_url") => {
            order_field(chunk, "image_url", &["url", "detail"]);
            &["image_url", "type"]
        }
        Some("resource") => {
            if let Some(content) = chunk.get_mut("content") {
                order_chunk(content);
            }
            &["uri", "content", "type"]
        }
        Some("document_url") => &["document_url", "type", "document_name"],
        Some("input_audio") => &["input_audio", "type"],
        Some("file") => &["file_id", "type"],
        Some("reference") => &["reference_ids", "type"],
        Some("resource_link") => &["uri", "type", "metadata"],
        Some("tool_file") => &["tool", "file_id", "type", "file_name", "file_type"],
        Some("tool_reference") => &["tool", "title", "type", "url", "favicon", "description"],
        _ => return,
    };
    order_fields(chunk, fields);
}

fn order_tool(tool: &mut Value) {
    let fields: &[&str] = match tool.get("type").and_then(Value::as_str) {
        Some("image_generation") => &["tool_configuration", "type"],
        Some("document_library") => &["library_ids", "tool_configuration", "type"],
        Some("connector") => {
            order_field(tool, "authorization", &["value", "type"]);
            &[
                "connector_id",
                "type",
                "authorization",
                "tool_configuration",
            ]
        }
        Some("function") | None => {
            order_field(
                tool,
                "function",
                &["name", "parameters", "description", "strict"],
            );
            &["function", "type"]
        }
        _ => return,
    };
    order_fields(tool, fields);
    order_field(
        tool,
        "tool_configuration",
        &["exclude", "include", "requires_confirmation"],
    );
}

fn order_guardrail(guardrail: &mut Value) {
    order_fields(
        guardrail,
        &["block_on_error", "moderation_llm_v1", "moderation_llm_v2"],
    );
    for field in ["moderation_llm_v1", "moderation_llm_v2"] {
        if let Some(config) = guardrail.get_mut(field) {
            order_fields(
                config,
                &[
                    "model_name",
                    "custom_category_thresholds",
                    "ignore_other_categories",
                    "action",
                ],
            );
            order_field(
                config,
                "custom_category_thresholds",
                &[
                    "sexual",
                    "hate_and_discrimination",
                    "violence_and_threats",
                    "dangerous_and_criminal_content",
                    "dangerous",
                    "criminal",
                    "selfharm",
                    "health",
                    "financial",
                    "law",
                    "pii",
                    "jailbreaking",
                ],
            );
        }
    }
}

fn array_field<'a>(value: &'a mut Value, field: &str) -> &'a mut [Value] {
    value
        .get_mut(field)
        .and_then(Value::as_array_mut)
        .map_or(&mut [], Vec::as_mut_slice)
}

fn order_field(value: &mut Value, field: &str, fields: &[&str]) {
    if let Some(value) = value.get_mut(field) {
        order_fields(value, fields);
    }
}

fn order_fields(value: &mut Value, fields: &[&str]) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    let mut ordered = Map::with_capacity(object.len());
    for field in fields {
        if let Some((key, value)) = object.shift_remove_entry(*field) {
            ordered.insert(key, value);
        }
    }
    // Keep extension fields and the order of free-form dictionaries such as tool parameters.
    ordered.append(object);
    *object = ordered;
}

/// The SDK calls Python's json.dumps with compact separators and default ASCII escaping.
struct AsciiJson;

impl Formatter for AsciiJson {
    fn write_string_fragment<W: ?Sized + Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> io::Result<()> {
        let mut start = 0;
        for (index, ch) in fragment.char_indices().filter(|&(_, ch)| ch >= '\u{7f}') {
            writer.write_all(&fragment.as_bytes()[start..index])?;
            for unit in ch.encode_utf16(&mut [0; 2]) {
                write!(writer, "\\u{unit:04x}")?;
            }
            start = index + ch.len_utf8();
        }
        writer.write_all(&fragment.as_bytes()[start..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_body_defaults_missing_temperature_and_reasoning_effort() {
        let mut body = serde_json::json!({"messages": [], "stream": true});

        assert_eq!(
            encode(&mut body).unwrap(),
            br#"{"messages":[],"temperature":1.0,"stream":true,"reasoning_effort":"high"}"#,
        );
    }

    #[test]
    fn chat_body_preserves_explicit_null_reasoning_effort() {
        let mut body = serde_json::json!({"messages": [], "reasoning_effort": null});

        assert_eq!(
            encode(&mut body).unwrap(),
            br#"{"messages":[],"temperature":1.0,"reasoning_effort":null}"#,
        );
    }

    #[test]
    fn chat_body_forwards_only_allowlisted_top_level_fields() {
        let mut body = serde_json::json!({
            "messages": [],
            "prompt_cache_key": "session",
            "stream_options": {"include_usage": true},
            "unknown_extension": true,
            "random_seed": 42,
            "watermarking": false,
        });

        assert_eq!(
            encode(&mut body).unwrap(),
            br#"{"messages":[],"temperature":1.0,"random_seed":42,"reasoning_effort":"high","watermarking":false}"#,
        );
    }

    #[test]
    fn chat_body_uses_sdk_field_order_and_ascii_escapes() {
        let mut body: Value = serde_json::from_str(
            r#"{
                "stream":false,
                "messages":[{"role":"user","content":"héllo 😀 \\u00e9\u007f"}],
                "model":"test-model",
                "tools":[{"type":"function","function":{"description":"été","parameters":{"z":{},"é":{}},"name":"f"}}],
                "metadata":{"z":"été","a":"ok"},
                "temperature":0.0,
                "reasoning_effort":"low"
            }"#,
        )
        .unwrap();
        let original = body.clone();
        let bytes = encode(&mut body).unwrap();

        assert_eq!(
            bytes,
            br#"{"model":"test-model","messages":[{"content":"h\u00e9llo \ud83d\ude00 \\u00e9\u007f","role":"user"}],"temperature":0.0,"stream":false,"metadata":{"z":"\u00e9t\u00e9","a":"ok"},"tools":[{"function":{"name":"f","parameters":{"z":{},"\u00e9":{}},"description":"\u00e9t\u00e9"},"type":"function"}],"reasoning_effort":"low"}"#,
        );
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), original);
    }
}
