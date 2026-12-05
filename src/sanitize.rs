//! Filters and orders transformed chat requests using the Mistral wire schema.

use serde_json::{Map, Value};

use Schema::{Array, Object, Opaque, Tagged};

/// Ordered field allowlist for Mistral's chat request wire format.
/// https://docs.mistral.ai/api/endpoint/chat
///
/// Field order follows the mistralai 3.5.0 SDK used by Vibe. Opaque values
/// include scalar fields and caller-defined objects such as JSON schemas.
const CHAT_REQUEST: Schema = Object(&[
    ("model", Opaque),
    ("messages", Array(&MESSAGE)),
    ("temperature", Opaque),
    ("top_p", Opaque),
    ("max_tokens", Opaque),
    ("stream", Opaque),
    ("stop", Opaque),
    ("random_seed", Opaque),
    ("metadata", Opaque),
    (
        "response_format",
        Object(&[
            ("type", Opaque),
            (
                "json_schema",
                Object(&[
                    ("name", Opaque),
                    // The SDK publishes schema_definition under its wire alias.
                    ("schema", Opaque),
                    ("description", Opaque),
                    ("strict", Opaque),
                ]),
            ),
        ]),
    ),
    ("tools", Array(&TOOL)),
    (
        "tool_choice",
        Object(&[("function", Object(&[("name", Opaque)])), ("type", Opaque)]),
    ),
    ("presence_penalty", Opaque),
    ("frequency_penalty", Opaque),
    ("min_tokens", Opaque),
    ("repetition_penalty", Opaque),
    ("top_k", Opaque),
    ("logprobs", Opaque),
    ("top_logprobs", Opaque),
    ("prompt_logprobs", Opaque),
    ("top_prompt_logprobs", Opaque),
    ("n", Opaque),
    (
        "prediction",
        Object(&[("type", Opaque), ("content", Opaque)]),
    ),
    ("parallel_tool_calls", Opaque),
    ("reasoning_effort", Opaque),
    ("prompt_mode", Opaque),
    ("guardrails", Array(&GUARDRAIL)),
    // The handler consumes prompt_cache_key for session affinity.
    ("service_tier", Opaque),
    ("safe_prompt", Opaque),
    ("watermarking", Opaque),
]);

const MESSAGE: Schema = Tagged {
    key: "role",
    variants: &[
        (
            "system",
            Object(&[("content", Array(&SYSTEM_CHUNK)), ("role", Opaque)]),
        ),
        ("user", USER_MESSAGE),
        (
            "assistant",
            Object(&[
                ("role", Opaque),
                ("content", Array(&CONTENT_CHUNK)),
                ("tool_calls", Array(&TOOL_CALL)),
                ("prefix", Opaque),
            ]),
        ),
        (
            "tool",
            Object(&[
                ("content", Array(&CONTENT_CHUNK)),
                ("role", Opaque),
                ("tool_call_id", Opaque),
                ("name", Opaque),
            ]),
        ),
    ],
    fallback: &USER_MESSAGE,
};

const USER_MESSAGE: Schema = Object(&[("content", Array(&CONTENT_CHUNK)), ("role", Opaque)]);

const TOOL_CALL: Schema = Object(&[
    (
        "function",
        Object(&[("name", Opaque), ("arguments", Opaque)]),
    ),
    ("id", Opaque),
    ("type", Opaque),
    ("index", Opaque),
]);

const SYSTEM_CHUNK: Schema = by_type(&[("text", TEXT_CHUNK), ("thinking", THINK_CHUNK)]);

const CONTENT_CHUNK: Schema = by_type(&[
    ("text", TEXT_CHUNK),
    ("thinking", THINK_CHUNK),
    ("image_url", IMAGE_CHUNK),
    (
        "document_url",
        Object(&[
            ("document_url", Opaque),
            ("type", Opaque),
            ("document_name", Opaque),
        ]),
    ),
    (
        "input_audio",
        Object(&[("input_audio", Opaque), ("type", Opaque)]),
    ),
    ("file", Object(&[("file_id", Opaque), ("type", Opaque)])),
    ("reference", REFERENCE_CHUNK),
    (
        "resource",
        Object(&[
            ("uri", Opaque),
            // The pinned SDK permits text or image content in an embedded resource.
            (
                "content",
                by_type(&[("text", TEXT_CHUNK), ("image_url", IMAGE_CHUNK)]),
            ),
            ("type", Opaque),
        ]),
    ),
    (
        "resource_link",
        Object(&[("uri", Opaque), ("type", Opaque), ("metadata", Opaque)]),
    ),
]);

const TEXT_CHUNK: Schema = Object(&[("text", Opaque), ("type", Opaque)]);

const IMAGE_CHUNK: Schema = Object(&[
    ("image_url", Object(&[("url", Opaque), ("detail", Opaque)])),
    ("type", Opaque),
]);

const REFERENCE_CHUNK: Schema = Object(&[("reference_ids", Opaque), ("type", Opaque)]);

const THINK_CHUNK: Schema = Object(&[
    (
        "thinking",
        Array(&by_type(&[
            ("text", TEXT_CHUNK),
            ("reference", REFERENCE_CHUNK),
            (
                "tool_reference",
                Object(&[
                    ("tool", Opaque),
                    ("title", Opaque),
                    ("type", Opaque),
                    ("url", Opaque),
                    ("favicon", Opaque),
                    ("description", Opaque),
                ]),
            ),
        ])),
    ),
    ("type", Opaque),
    ("signature", Opaque),
    ("closed", Opaque),
]);

const TOOL: Schema = Tagged {
    key: "type",
    variants: &[
        ("function", FUNCTION_TOOL),
        (
            "image_generation",
            Object(&[("tool_configuration", TOOL_CONFIGURATION), ("type", Opaque)]),
        ),
        (
            "document_library",
            Object(&[
                ("library_ids", Opaque),
                ("tool_configuration", TOOL_CONFIGURATION),
                ("type", Opaque),
            ]),
        ),
        (
            "connector",
            Object(&[
                ("connector_id", Opaque),
                ("type", Opaque),
                (
                    "authorization",
                    Object(&[("value", Opaque), ("type", Opaque)]),
                ),
                ("tool_configuration", TOOL_CONFIGURATION),
            ]),
        ),
    ],
    // The SDK uses the function shape for tools with omitted or unrecognized types.
    fallback: &FUNCTION_TOOL,
};

const FUNCTION_TOOL: Schema = Object(&[
    (
        "function",
        Object(&[
            ("name", Opaque),
            ("parameters", Opaque),
            ("description", Opaque),
            ("strict", Opaque),
        ]),
    ),
    ("type", Opaque),
]);

const TOOL_CONFIGURATION: Schema = Object(&[
    ("exclude", Opaque),
    ("include", Opaque),
    ("requires_confirmation", Opaque),
]);

const GUARDRAIL: Schema = Object(&[
    ("block_on_error", Opaque),
    (
        "moderation_llm_v1",
        Object(&[
            ("model_name", Opaque),
            (
                "custom_category_thresholds",
                Object(&[
                    ("sexual", Opaque),
                    ("hate_and_discrimination", Opaque),
                    ("violence_and_threats", Opaque),
                    ("dangerous_and_criminal_content", Opaque),
                    ("selfharm", Opaque),
                    ("health", Opaque),
                    ("financial", Opaque),
                    ("law", Opaque),
                    ("pii", Opaque),
                ]),
            ),
            ("ignore_other_categories", Opaque),
            ("action", Opaque),
        ]),
    ),
    (
        "moderation_llm_v2",
        Object(&[
            ("model_name", Opaque),
            (
                "custom_category_thresholds",
                Object(&[
                    ("sexual", Opaque),
                    ("hate_and_discrimination", Opaque),
                    ("violence_and_threats", Opaque),
                    ("dangerous", Opaque),
                    ("criminal", Opaque),
                    ("selfharm", Opaque),
                    ("health", Opaque),
                    ("financial", Opaque),
                    ("law", Opaque),
                    ("pii", Opaque),
                    ("jailbreaking", Opaque),
                ]),
            ),
            ("ignore_other_categories", Opaque),
            ("action", Opaque),
        ]),
    ),
]);

enum Schema {
    Opaque,
    Object(&'static [(&'static str, Schema)]),
    Array(&'static Schema),
    Tagged {
        key: &'static str,
        variants: &'static [(&'static str, Schema)],
        fallback: &'static Schema,
    },
}

const fn by_type(variants: &'static [(&'static str, Schema)]) -> Schema {
    Tagged {
        key: "type",
        variants,
        fallback: &Object(&[("type", Opaque)]),
    }
}

impl Schema {
    fn sanitize(&self, value: &mut Value) {
        match self {
            Opaque => {}
            Object(fields) => {
                let Some(object) = value.as_object_mut() else {
                    return;
                };
                let mut ordered = Map::with_capacity(object.len().min(fields.len()));
                for (name, schema) in *fields {
                    if let Some((key, mut value)) = object.shift_remove_entry(*name) {
                        schema.sanitize(&mut value);
                        ordered.insert(key, value);
                    }
                }
                *object = ordered;
            }
            Array(item) => {
                if let Some(items) = value.as_array_mut() {
                    for value in items {
                        item.sanitize(value);
                    }
                }
            }
            Tagged {
                key,
                variants,
                fallback,
            } => {
                let tag = value.get(*key).and_then(Value::as_str);
                let schema = variants
                    .iter()
                    .find(|(name, _)| Some(*name) == tag)
                    .map_or(*fallback, |(_, schema)| schema);
                schema.sanitize(value);
            }
        }
    }
}

pub fn request(body: &mut Value) {
    CHAT_REQUEST.sanitize(body);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_body_forwards_only_allowlisted_top_level_fields() {
        let mut body = json!({
            "messages": [],
            "prompt_cache_key": "session",
            "stream_options": {"include_usage": true},
            "unknown_extension": true,
            "random_seed": 42,
            "watermarking": false,
        });

        request(&mut body);

        assert_eq!(
            body,
            json!({"messages": [], "random_seed": 42, "watermarking": false}),
        );
    }

    #[test]
    fn chat_body_forwards_only_documented_message_fields_by_role() {
        let tool_calls = json!([{
            "function": {"name": "lookup", "arguments": {"index": 7}},
            "id": "call12345",
            "type": "function",
            "index": 0,
        }]);
        let mut body = json!({"messages": [
            {"role": "system", "content": "instructions", "name": "system-name"},
            {"role": "user", "content": "question", "prefix": true},
            {
                "role": "assistant", "content": [{"type": "thinking", "thinking": [
                    {"type": "text", "text": "Call lookup."},
                ]}], "tool_calls": tool_calls, "prefix": false, "refusal": null, "index": 0,
            },
            {
                "role": "tool", "content": "answer", "tool_call_id": "call12345",
                "name": "lookup", "metadata": {},
            },
        ]});

        request(&mut body);

        assert_eq!(
            body["messages"],
            json!([
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "question"},
                {
                    "role": "assistant", "tool_calls": tool_calls, "prefix": false,
                    "content": [{"type": "thinking", "thinking": [
                        {"type": "text", "text": "Call lookup."},
                    ]}],
                },
                {"role": "tool", "content": "answer", "tool_call_id": "call12345", "name": "lookup"},
            ])
        );
    }

    #[test]
    fn sanitizes_content_and_tool_calls_without_filtering_open_maps() {
        let mut body = json!({"messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/image", "extra": 1}},
                {"type": "image_url", "image_url": "https://example.com/image"},
                {"type": "resource", "uri": "resource://example", "content": {
                    "type": "text", "text": "embedded", "extra": 1,
                }},
                {"type": "resource_link", "uri": "resource://example", "metadata": {"extra": 1}},
            ]},
            {"role": "assistant", "content": [
                {"type": "thinking", "signature": "opaque", "closed": false, "thinking": [
                    {"type": "text", "text": "Look it up.", "extra": 1},
                ]},
            ], "tool_calls": [
                {"id": "call12345", "index": 0, "extra": 1, "function": {
                    "name": "lookup", "arguments": {"extra": 1}, "extra": 1,
                }},
            ]},
            {"role": "system", "content": [{"type": "image_url", "image_url": "unexpected"}]},
        ]});

        request(&mut body);

        assert_eq!(
            body["messages"],
            json!([
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.com/image"}},
                    {"type": "image_url", "image_url": "https://example.com/image"},
                    {"type": "resource", "uri": "resource://example", "content": {
                        "type": "text", "text": "embedded",
                    }},
                    {"type": "resource_link", "uri": "resource://example", "metadata": {"extra": 1}},
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "signature": "opaque", "closed": false, "thinking": [
                        {"type": "text", "text": "Look it up."},
                    ]},
                ], "tool_calls": [
                    {"id": "call12345", "index": 0, "function": {
                        "name": "lookup", "arguments": {"extra": 1},
                    }},
                ]},
                {"role": "system", "content": [{"type": "image_url"}]},
            ])
        );
    }

    #[test]
    fn sanitizes_completion_options_and_preserves_caller_schemas() {
        let schema = json!({"type": "object", "properties": {"extra": {"type": "number"}}});
        let mut body = json!({
            "tools": [
                {"function": {"name": "lookup", "parameters": schema, "extra": true}},
                {"type": "connector", "connector_id": "example",
                    "authorization": {"type": "api-key", "value": "test", "extra": true},
                    "tool_configuration": {"include": ["lookup"], "extra": true},
                    "extra": true},
            ],
            "tool_choice": {"type": "function", "function": {"name": "lookup", "extra": true}},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "schema": schema, "strict": true, "extra": true,
            }},
            "prediction": {"type": "content", "content": "answer", "extra": true},
            "guardrails": [{"moderation_llm_v1": {"custom_category_thresholds": {
                "dangerous_and_criminal_content": 0.5, "dangerous": 0.5,
            }}, "moderation_llm_v2": {"custom_category_thresholds": {
                "dangerous_and_criminal_content": 0.5, "dangerous": 0.5,
            }}, "extra": true}],
        });

        request(&mut body);

        assert_eq!(
            body,
            json!({
                "tools": [
                    {"function": {"name": "lookup", "parameters": schema}},
                    {"type": "connector", "connector_id": "example",
                        "authorization": {"type": "api-key", "value": "test"},
                        "tool_configuration": {"include": ["lookup"]}},
                ],
                "tool_choice": {"type": "function", "function": {"name": "lookup"}},
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "answer", "schema": schema, "strict": true,
                }},
                "prediction": {"type": "content", "content": "answer"},
                "guardrails": [{"moderation_llm_v1": {"custom_category_thresholds": {
                    "dangerous_and_criminal_content": 0.5,
                }}, "moderation_llm_v2": {"custom_category_thresholds": {"dangerous": 0.5}}}],
            })
        );
    }
}
