//! Chat completions for Mistral's OpenAI-compatible API.
//!
//! Upstream requests use the key Vibe stores and an allowlist of client headers.
//!
//! Additional features:
//! - Forwards x-affinity header (or uses a generated session ID) for Mistral's prompt cache
//! - Rewrites Mistral's context overflow errors to OpenCode-compatible format

use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde_json::Value;
use tracing::{info, warn};

use crate::key;
use crate::overflow::rewrite_overflow_response;
use crate::session::{self, AFFINITY_HEADER, Sessions};
use crate::vibe::{self, VibeIdentity};
use crate::{sanitize, transform};

/// Client headers copied directly upstream to describe the request body.
const ALLOWED_CLIENT_HEADERS: [HeaderName; 2] = [header::CONTENT_TYPE, header::CONTENT_ENCODING];

/// Response headers never relayed downstream.
const RESP_DROP_HEADERS: [&str; 2] = ["content-length", "transfer-encoding"];

pub struct AppState {
    /// Shared client for upstream requests.
    pub client: wreq::Client,
    /// Shared client for chat completions, mirroring Vibe's transport pool.
    pub chat_client: wreq::Client,
    /// Upstream base, e.g. `https://api.mistral.ai/v1` (no trailing slash).
    pub api_base: String,
    /// Optional key clients must present to the proxy itself.
    pub proxy_api_key: Option<String>,
    /// The vibe fingerprint stamped onto forwarded requests.
    pub vibe: VibeIdentity,
    pub sessions: Sessions,
    pub novibe_sessions: Sessions,
}

#[derive(Clone, Copy)]
enum ChatMode {
    Vibe,
    NoVibe,
}

fn prepare_chat(state: &AppState, mode: ChatMode, headers: &HeaderMap, body: &mut Value) -> String {
    let key = session::session_key(headers, body).map(str::to_owned);
    let (sessions, metadata) = match mode {
        // Reserve the metadata field's wire position before sanitization orders the request.
        ChatMode::Vibe => (&state.sessions, Some(Value::Null)),
        ChatMode::NoVibe => (&state.novibe_sessions, None),
    };
    transform::request(body, metadata);
    sanitize::request(body);

    let attribution = sessions.attribute(key, headers, body);
    if let ChatMode::Vibe = mode {
        body["metadata"] = state.vibe.request_metadata(
            &attribution.affinity,
            attribution.call_type,
            &attribution.message_id,
        );
    }
    attribution.affinity
}

pub(crate) fn openai_error(status: StatusCode, message: String, err_type: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": err_type }
        })),
    )
        .into_response()
}

pub(crate) fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Box<Response>> {
    let Some(expected) = state.proxy_api_key.as_deref() else {
        return Ok(());
    };
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    let alt = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    if bearer == Some(expected) || alt == Some(expected) {
        Ok(())
    } else {
        Err(Box::new(openai_error(
            StatusCode::UNAUTHORIZED,
            "Invalid API key".to_string(),
            "invalid_request_error",
        )))
    }
}

pub async fn health() -> impl IntoResponse {
    (StatusCode::OK, "I'm alive!")
}

async fn forward_chat(
    state: &AppState,
    mode: ChatMode,
    query: Option<&str>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = check_auth(state, &headers) {
        return *resp;
    }
    let mut body = match serde_json::from_slice::<Value>(&body) {
        Ok(body) if body.is_object() => body,
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "Chat request body must be a valid JSON object".to_string(),
                "invalid_request_error",
            );
        }
    };
    let Some(key) = key::resolve_api_key() else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "no Mistral API key available; run `vibe --setup` first".to_string(),
            "server_error",
        );
    };

    let mut url = format!("{}/chat/completions", state.api_base);
    if let Some(q) = query.filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q);
    }

    let model = body.get("model").and_then(Value::as_str).map(str::to_owned);
    let stream_requested = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let affinity_value = prepare_chat(state, mode, &headers, &mut body);
    let body = match vibe::encode_chat_request(&body) {
        Ok(body) => body,
        Err(error) => {
            warn!("failed to encode chat request: {error}");
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to encode chat request body".to_string(),
                "server_error",
            );
        }
    };
    info!(
        "proxy request: POST /chat/completions{} (model: {}, stream: {})",
        if stream_requested { " [stream]" } else { "" },
        model.as_deref().unwrap_or("-"),
        stream_requested
    );

    // Vibe borrows a client from a process-shared transport pool for each
    // completion, so chat requests reuse pooled connections.
    let request = state.chat_client.post(&url).bearer_auth(&key);
    let user_agent = match mode {
        ChatMode::Vibe => state.vibe.user_agent(),
        ChatMode::NoVibe => vibe::HTTPX_USER_AGENT.to_owned(),
    };
    let request = sanitize_request_headers(request, &headers)
        .header(AFFINITY_HEADER, &affinity_value)
        .header(header::USER_AGENT, user_agent);
    let request = chat_request(request, &headers, stream_requested);

    let upstream_resp = match request.body(body).send().await {
        Ok(r) => r,
        Err(e) => {
            warn!("upstream request to {url} failed: {e}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                format!("Mistral request failed: {e}"),
                "server_error",
            );
        }
    };

    let status = upstream_resp.status();
    let upstream_headers = upstream_resp.headers().clone();

    // For non-streaming BAD_REQUEST responses, check for overflow errors
    if status == StatusCode::BAD_REQUEST && !stream_requested {
        // Need to check for overflow errors - consume the body
        if let Ok(body_bytes) = upstream_resp.bytes().await {
            if let Some(rewritten) = rewrite_overflow_response(status, &body_bytes) {
                return rewritten;
            }
            // If not rewritten, use the original body
            let mut response = Response::builder().status(status);
            {
                let headers_mut = response.headers_mut().unwrap();
                for (name, value) in upstream_headers.iter() {
                    let lower = name.as_str().to_ascii_lowercase();
                    if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                        continue;
                    }
                    if let (Ok(n), Ok(v)) = (
                        HeaderName::from_bytes(name.as_str().as_bytes()),
                        HeaderValue::from_bytes(value.as_bytes()),
                    ) {
                        headers_mut.insert(n, v);
                    }
                }
            }
            return response.body(Body::from(body_bytes)).unwrap();
        }
        // If we couldn't read the body or it's streaming, fall through
        // But we already consumed the response, so we need to return an error
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "Failed to read upstream response body".to_string(),
            "server_error",
        );
    }

    // For streaming or non-error responses, forward as-is
    let mut response = Response::builder().status(status);
    {
        let headers_mut = response.headers_mut().unwrap();
        for (name, value) in upstream_headers.iter() {
            let lower = name.as_str().to_ascii_lowercase();
            if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                continue;
            }
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_str().as_bytes()),
                HeaderValue::from_bytes(value.as_bytes()),
            ) {
                headers_mut.insert(n, v);
            }
        }
    }

    // Chat completions get Mistral's chunk-array content rewritten to the
    // OpenAI-compatible shape (string content + reasoning_content) on the fly.
    if !stream_requested {
        // Buffer the JSON body and rewrite message.content.
        if let Ok(body_bytes) = upstream_resp.bytes().await {
            if let Ok(mut v) = serde_json::from_slice::<Value>(&body_bytes) {
                transform::completion_response(&mut v);
                if let Ok(rewritten) = serde_json::to_vec(&v) {
                    let mut resp2 = Response::builder().status(status);
                    {
                        let hm = resp2.headers_mut().unwrap();
                        for (name, value) in upstream_headers.iter() {
                            let lower = name.as_str().to_ascii_lowercase();
                            if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                                continue;
                            }
                            if let (Ok(n), Ok(val)) = (
                                HeaderName::from_bytes(name.as_str().as_bytes()),
                                HeaderValue::from_bytes(value.as_bytes()),
                            ) {
                                hm.insert(n, val);
                            }
                        }
                        hm.insert(header::CONTENT_LENGTH, HeaderValue::from(rewritten.len()));
                    }
                    return resp2.body(Body::from(rewritten)).unwrap();
                }
            }
            // Unparseable: relay original bytes.
            let mut resp2 = Response::builder().status(status);
            {
                let hm = resp2.headers_mut().unwrap();
                for (name, value) in upstream_headers.iter() {
                    let lower = name.as_str().to_ascii_lowercase();
                    if RESP_DROP_HEADERS.contains(&lower.as_str()) {
                        continue;
                    }
                    if let (Ok(n), Ok(val)) = (
                        HeaderName::from_bytes(name.as_str().as_bytes()),
                        HeaderValue::from_bytes(value.as_bytes()),
                    ) {
                        hm.insert(n, val);
                    }
                }
            }
            return resp2.body(Body::from(body_bytes)).unwrap();
        }
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "Failed to read upstream response body".to_string(),
            "server_error",
        );
    }

    // Keep the chat client alive until the response stream is dropped.
    let chat_client = state.chat_client.clone();
    let stream = upstream_resp.bytes_stream().map(move |chunk| {
        let _ = &chat_client;
        chunk.map_err(std::io::Error::other)
    });
    let stream = transform::SseNormalizer::new(stream);
    response.body(Body::from_stream(stream)).unwrap()
}

fn chat_request(
    mut request: wreq::RequestBuilder,
    headers: &HeaderMap,
    stream: bool,
) -> wreq::RequestBuilder {
    if !headers.contains_key(header::CONTENT_TYPE) {
        request = request.header(header::CONTENT_TYPE, "application/json");
    }

    request
        .orig_headers(vibe::chat_header_order())
        .gzip(true)
        .deflate(true)
        .brotli(true)
        .zstd(true)
        .header(header::ACCEPT_ENCODING, vibe::HTTPX_ACCEPT_ENCODING)
        .header(header::CONNECTION, "keep-alive")
        .header(
            header::ACCEPT,
            if stream {
                "text/event-stream"
            } else {
                "application/json"
            },
        )
}

fn sanitize_request_headers(
    request: wreq::RequestBuilder,
    headers: &HeaderMap,
) -> wreq::RequestBuilder {
    let mut allowed = HeaderMap::new();
    for name in ALLOWED_CLIENT_HEADERS {
        for value in headers.get_all(&name) {
            allowed.append(&name, value.clone());
        }
    }
    request.headers(allowed)
}

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    handle_chat(&state, ChatMode::Vibe, req).await
}

pub async fn novibe_chat_completions(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    handle_chat(&state, ChatMode::NoVibe, req).await
}

async fn handle_chat(state: &AppState, mode: ChatMode, req: axum::extract::Request) -> Response {
    let (parts, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("failed to read request body: {e}"),
                "invalid_request_error",
            );
        }
    };
    forward_chat(state, mode, parts.uri.query(), parts.headers, bytes).await
}

pub fn build_client(timeout: Duration) -> wreq::Client {
    client_builder(timeout)
        .redirect(wreq::redirect::Policy::limited(10))
        .build()
        .expect("failed to build HTTP client")
}

/// The shared chat-completion client, with Vibe's transport-pool keepalive
/// settings: a 30-second pool idle timeout and TCP keepalive probes after
/// 30 seconds, in 10-second intervals, up to 3 probes
/// (`harness/.../vibe/_http_pool.py`).
pub fn build_chat_client(timeout: Duration) -> wreq::Client {
    client_builder(timeout)
        .pool_idle_timeout(Duration::from_secs(30))
        .tcp_keepalive(Duration::from_secs(30))
        .tcp_keepalive_interval(Duration::from_secs(10))
        .tcp_keepalive_retries(3)
        .redirect(wreq::redirect::Policy::limited(10))
        .build()
        .expect("failed to build chat HTTP client")
}

fn client_builder(timeout: Duration) -> wreq::ClientBuilder {
    wreq::Client::builder()
        .http1_only()
        .default_headers(HeaderMap::from_iter([(
            header::ACCEPT,
            HeaderValue::from_static("*/*"),
        )]))
        .no_gzip()
        .no_deflate()
        .no_brotli()
        .no_zstd()
        .timeout(timeout)
        .connect_timeout(Duration::from_secs(30))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[test]
    fn chat_request_transforms_then_uses_sdk_wire_format() {
        let mut body: Value = serde_json::from_str(
            r#"{
                "stream":false,
                "messages":[{"role":"user","content":"héllo 😀 \\u00e9\u007f"}],
                "model":"test-model",
                "tools":[{"type":"function","function":{"description":"été","parameters":{"z":{},"é":{}},"name":"f"}}],
                "metadata":{"z":"été","a":"ok"},
                "temperature":0.0,
                "max_completion_tokens":256,
                "reasoning_effort":"low"
            }"#,
        )
        .unwrap();
        let metadata = body["metadata"].clone();
        transform::request(&mut body, Some(metadata));
        sanitize::request(&mut body);
        let bytes = vibe::encode_chat_request(&body).unwrap();

        assert_eq!(
            bytes,
            br#"{"model":"test-model","messages":[{"content":"h\u00e9llo \ud83d\ude00 \\u00e9\u007f","role":"user"}],"temperature":0.0,"max_tokens":256,"stream":false,"metadata":{"z":"\u00e9t\u00e9","a":"ok"},"tools":[{"function":{"name":"f","parameters":{"z":{},"\u00e9":{}},"description":"\u00e9t\u00e9"},"type":"function"}],"reasoning_effort":"low"}"#,
        );
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), body);
    }

    #[test]
    fn keyless_chat_matches_the_sanitized_history_through_the_last_user() {
        let state = AppState {
            client: build_client(Duration::from_secs(5)),
            chat_client: build_chat_client(Duration::from_secs(5)),
            api_base: String::new(),
            proxy_api_key: None,
            vibe: VibeIdentity::load(),
            sessions: Sessions::new().unwrap(),
            novibe_sessions: Sessions::new().unwrap(),
        };
        let mut headers = HeaderMap::new();
        let mut first = json!({"messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "continue", "name": "ignored"}
        ]});
        let first_affinity = prepare_chat(&state, ChatMode::Vibe, &headers, &mut first);
        let first_metadata = &first["metadata"];
        assert_eq!(first_metadata["call_type"], "main_call");
        assert_eq!(first_metadata["session_id"], first_affinity);

        let mut followup = json!({"tools": [], "messages": [
            {"content": "instructions", "role": "system"},
            {"content": "continue", "role": "user"},
            {"role": "assistant", "tool_calls": [{"id": "lookup-1"}]},
            {"role": "tool", "tool_call_id": "lookup-1", "content": "done"}
        ]});
        let followup_affinity = prepare_chat(&state, ChatMode::Vibe, &headers, &mut followup);
        assert_eq!(followup_affinity, first_affinity);
        assert_eq!(followup["metadata"]["session_id"], followup_affinity);
        assert_eq!(
            followup["metadata"]["message_id"],
            first_metadata["message_id"]
        );
        assert_eq!(followup["metadata"]["call_type"], "secondary_call");

        let mut next = followup.clone();
        next["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "user", "content": "continue"}));
        let next_affinity = prepare_chat(&state, ChatMode::Vibe, &headers, &mut next);
        assert_eq!(next_affinity, first_affinity);
        assert_eq!(next["metadata"]["session_id"], next_affinity);
        assert_ne!(next["metadata"]["message_id"], first_metadata["message_id"]);
        assert_eq!(next["metadata"]["call_type"], "main_call");
        let next_id = next["metadata"]["message_id"].clone();

        let mut edited = first.clone();
        edited["messages"][0]["content"] = json!("different instructions");
        let edited_affinity = prepare_chat(&state, ChatMode::Vibe, &headers, &mut edited);
        assert_ne!(edited_affinity, first_affinity);
        assert_ne!(
            edited["metadata"]["message_id"],
            first_metadata["message_id"]
        );
        assert_eq!(edited["metadata"]["call_type"], "main_call");

        headers.insert("x-vibe-call-type", HeaderValue::from_static("custom_call"));
        assert_eq!(
            prepare_chat(&state, ChatMode::Vibe, &headers, &mut next),
            next_affinity
        );
        assert_eq!(next["metadata"]["message_id"], next_id);
        assert_eq!(next["metadata"]["call_type"], "custom_call");

        let mut keyed = next.clone();
        keyed["prompt_cache_key"] = json!("explicit-session");
        assert_eq!(
            prepare_chat(&state, ChatMode::Vibe, &HeaderMap::new(), &mut keyed),
            "explicit-session"
        );
        assert_eq!(keyed["metadata"]["session_id"], "explicit-session");
        assert_eq!(keyed["metadata"]["call_type"], "secondary_call");
        assert_eq!(keyed["metadata"]["message_id"], next_id);
        assert!(keyed.get("prompt_cache_key").is_none());
    }

    #[test]
    fn novibe_chat_strips_metadata_and_tracks_history_separately() {
        let state = AppState {
            client: build_client(Duration::from_secs(5)),
            chat_client: build_chat_client(Duration::from_secs(5)),
            api_base: String::new(),
            proxy_api_key: None,
            vibe: VibeIdentity::load(),
            sessions: Sessions::new().unwrap(),
            novibe_sessions: Sessions::new().unwrap(),
        };
        let headers = HeaderMap::new();
        let mut vibe = json!({
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": {"client_name": "example"}
        });
        let mut novibe = vibe.clone();
        let vibe_affinity = prepare_chat(&state, ChatMode::Vibe, &headers, &mut vibe);
        let novibe_affinity = prepare_chat(&state, ChatMode::NoVibe, &headers, &mut novibe);
        assert_ne!(vibe_affinity, novibe_affinity);
        assert!(novibe.get("metadata").is_none());

        novibe["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "user", "content": "continue"}));
        assert_eq!(
            prepare_chat(&state, ChatMode::NoVibe, &headers, &mut novibe),
            novibe_affinity
        );
        assert_eq!(
            prepare_chat(&state, ChatMode::Vibe, &headers, &mut vibe),
            vibe_affinity
        );

        novibe["prompt_cache_key"] = json!("explicit-session");
        assert_eq!(
            prepare_chat(&state, ChatMode::NoVibe, &headers, &mut novibe),
            "explicit-session"
        );
        assert!(novibe.get("metadata").is_none());
        assert!(novibe.get("prompt_cache_key").is_none());
    }

    #[tokio::test]
    async fn chat_request_matches_vibe_http1_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap();
        let client = build_client(Duration::from_secs(5));

        for (stream, accept) in [(false, "application/json"), (true, "text/event-stream")] {
            let mut downstream = HeaderMap::new();
            downstream.insert(
                header::ACCEPT_ENCODING,
                HeaderValue::from_static("identity"),
            );
            downstream.insert(header::CONNECTION, HeaderValue::from_static("close"));
            let request = client
                .post(format!("http://{host}/v1/chat/completions"))
                .bearer_auth("upstream-key")
                .header(
                    header::USER_AGENT,
                    "mistral-client-python/Mistral-Vibe/3.2.0",
                )
                .header(AFFINITY_HEADER, "test-session");
            let request = sanitize_request_headers(request, &downstream);
            let request = chat_request(request, &downstream, stream).body("{}");

            let capture = async {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut head = String::new();
                loop {
                    let next = head.len();
                    assert_ne!(socket.read_line(&mut head).await.unwrap(), 0);
                    if &head[next..] == "\r\n" {
                        break;
                    }
                }
                let mut body = [0; 2];
                socket.read_exact(&mut body).await.unwrap();
                assert_eq!(&body, b"{}");
                socket
                    .write_all(b"HTTP/1.1 204 No Content\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
                head
            };

            let (response, head) = tokio::time::timeout(Duration::from_secs(5), async {
                tokio::join!(request.send(), capture)
            })
            .await
            .unwrap();
            assert_eq!(response.unwrap().status(), StatusCode::NO_CONTENT);
            assert_eq!(
                head,
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\n\
                     Host: {host}\r\n\
                     Accept-Encoding: gzip, deflate, br, zstd\r\n\
                     Connection: keep-alive\r\n\
                     Accept: {accept}\r\n\
                     user-agent: mistral-client-python/Mistral-Vibe/3.2.0\r\n\
                     Authorization: Bearer upstream-key\r\n\
                     content-type: application/json\r\n\
                     x-affinity: test-session\r\n\
                     Content-Length: 2\r\n\r\n"
                )
            );
        }
    }

    #[test]
    fn forwards_only_allowlisted_client_headers() {
        let mut headers = HeaderMap::new();
        for name in [
            "authorization",
            "x-api-key",
            "cookie",
            "proxy-authorization",
            "x-custom-token",
            "x-opencode-session-id",
            "x-vibe-call-type",
            "x-affinity",
            "user-agent",
            "accept",
            "accept-encoding",
            "connection",
        ] {
            headers.insert(name, HeaderValue::from_static("client-value"));
        }
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        headers.append(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
        headers.append(header::CONTENT_ENCODING, HeaderValue::from_static("br"));

        let request = wreq::Client::new()
            .post("http://127.0.0.1/chat/completions")
            .bearer_auth("upstream-key");
        let request = sanitize_request_headers(request, &headers).build().unwrap();
        let upstream = request.headers();

        assert_eq!(upstream.len(), 4);
        assert_eq!(upstream[header::AUTHORIZATION], "Bearer upstream-key");
        assert_eq!(upstream[header::CONTENT_TYPE], "application/json");
        assert!(
            upstream
                .get_all(header::CONTENT_ENCODING)
                .iter()
                .eq(["gzip", "br"])
        );
    }
}
