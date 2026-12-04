//! Chat completions and model listing for Mistral's OpenAI-compatible API.
//!
//! Upstream requests use the key Vibe stores and an allowlist of client headers.
//!
//! Additional features:
//! - Forwards x-affinity header (or uses a generated session ID) for Mistral's prompt cache
//! - Rewrites Mistral's context overflow errors to OpenCode-compatible format

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use lru::LruCache;
use serde_json::Value;
use tracing::{info, warn};
use uuid::Uuid;

use crate::chat_body;
use crate::key;
use crate::normalize;
use crate::overflow::rewrite_overflow_response;
use crate::python_tls::PythonTls;
use crate::vibe::{self, VibeIdentity};

/// The model ID Vibe uses by default.
const DEFAULT_MODEL_NAME: &str = "mistral-large-4-0";

/// Client headers copied directly upstream to describe the request body.
const ALLOWED_CLIENT_HEADERS: [HeaderName; 2] = [header::CONTENT_TYPE, header::CONTENT_ENCODING];

/// Response headers never relayed downstream.
const RESP_DROP_HEADERS: [&str; 2] = ["content-length", "transfer-encoding"];

/// Header name for session affinity
const AFFINITY_HEADER: &str = "x-affinity";

/// Header name for OpenCode session ID
const SESSION_ID_HEADER: &str = "x-opencode-session-id";

/// Per-request override of vibe's call attribution (`x-vibe-call-type`).
const CALL_TYPE_HEADER: &str = "x-vibe-call-type";

const SESSION_CAPACITY: NonZeroUsize = NonZeroUsize::new(10_000).unwrap();

pub struct AppState {
    /// Shared client for model listing and native HTTPS.
    pub client: wreq::Client,
    pub python_tls: Option<PythonTls>,
    pub upstream_timeout: Duration,
    /// Upstream base, e.g. `https://api.mistral.ai/v1` (no trailing slash).
    pub api_base: String,
    /// Optional key clients must present to the proxy itself.
    pub proxy_api_key: Option<String>,
    /// The vibe fingerprint stamped onto forwarded requests.
    pub vibe: VibeIdentity,
    pub sessions: Mutex<Sessions>,
}

pub struct Sessions(LruCache<String, Turn>);

struct Turn {
    user_count: usize,
    timestamp: u128,
}

impl Default for Sessions {
    fn default() -> Self {
        Self(LruCache::new(SESSION_CAPACITY))
    }
}

impl Sessions {
    fn attribution(&mut self, key: Option<&str>, user_count: usize) -> (u128, &'static str) {
        let previous = key.and_then(|key| self.0.get(key));
        if let Some(turn) = previous.filter(|turn| turn.user_count == user_count) {
            return (turn.timestamp, "secondary_call");
        }

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let timestamp = previous.map_or(nanos, |turn| nanos.max(turn.timestamp + 1));
        if let Some(key) = key {
            self.0.put(
                key.to_owned(),
                Turn {
                    user_count,
                    timestamp,
                },
            );
        }
        (timestamp, "main_call")
    }
}

fn session_key<'a>(headers: &'a HeaderMap, chat: &'a Value) -> Option<&'a str> {
    [AFFINITY_HEADER, SESSION_ID_HEADER]
        .into_iter()
        .filter_map(|name| headers.get(name)?.to_str().ok())
        .find(|value| !value.trim().is_empty())
        .or_else(|| {
            let key = chat.get("prompt_cache_key")?.as_str()?;
            (!key.trim().is_empty() && HeaderValue::from_str(key).is_ok()).then_some(key)
        })
}

fn openai_error(status: StatusCode, message: String, err_type: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": err_type }
        })),
    )
        .into_response()
}

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), Box<Response>> {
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

async fn forward_models(state: &AppState, key: &str) -> Response {
    let request = vibe::models_request(&state.client, &state.api_base, key);
    let upstream = match PythonTls::send(state.python_tls.as_ref(), request).await {
        Ok(response) => response,
        Err(error) => {
            warn!("upstream /models request failed: {error}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "Mistral model list request failed".to_string(),
                "server_error",
            );
        }
    };

    let status = upstream.status();
    let mut headers = upstream.headers().clone();
    let connection_headers: Vec<HeaderName> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| name.trim().parse().ok())
        .collect();
    for name in connection_headers {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }

    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    response
}

async fn forward_chat(
    state: &AppState,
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

    // Session affinity, shared by the x-affinity header and the body's
    // metadata.session_id, exactly like vibe routes one session's requests.
    let downstream_key = session_key(&headers, &body);
    let affinity_value = downstream_key
        .map(str::to_owned)
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let user_count = body
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|message| message.get("role").and_then(Value::as_str) == Some("user"))
        .count();
    let (timestamp, default_call_type) = state
        .sessions
        .lock()
        .unwrap()
        .attribution(downstream_key, user_count);
    let call_type = headers
        .get(CALL_TYPE_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_call_type);
    let message_id = format!("rs-{timestamp:x}");

    let model = body.get("model").and_then(Value::as_str).map(str::to_owned);
    let stream_requested = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if !body["model"].is_string() {
        body["model"] = Value::String(DEFAULT_MODEL_NAME.to_owned());
    }
    normalize::normalize_request(&mut body);
    body["metadata"] = state
        .vibe
        .request_metadata(&affinity_value, call_type, &message_id);
    let body = match chat_body::encode(&mut body) {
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

    // Vibe opens a new client for each completion, even with HTTP keep-alive.
    let chat_client = build_client(state.upstream_timeout);
    let request = chat_client.post(&url).bearer_auth(&key);
    let request = sanitize_request_headers(request, &headers)
        .header(AFFINITY_HEADER, &affinity_value)
        .header(header::USER_AGENT, state.vibe.user_agent());
    let request = chat_request(request, &headers, stream_requested);

    let upstream_resp = match PythonTls::send(state.python_tls.as_ref(), request.body(body)).await {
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
                normalize::normalize_completion(&mut v);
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
    let stream = upstream_resp.bytes_stream().map(move |chunk| {
        let _ = &chat_client;
        chunk.map_err(std::io::Error::other)
    });
    let stream = normalize::SseNormalizer::new(stream);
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
    forward_chat(&state, parts.uri.query(), parts.headers, bytes).await
}

pub async fn models_route(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(resp) = check_auth(&state, &headers) {
        return *resp;
    }
    let Some(key) = key::resolve_api_key() else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "no Mistral API key available; run `vibe --setup` first".to_string(),
            "server_error",
        );
    };
    forward_models(&state, &key).await
}

pub fn build_client(timeout: Duration) -> wreq::Client {
    client_builder(timeout)
        .redirect(wreq::redirect::Policy::limited(10))
        .build()
        .expect("failed to build HTTP client")
}

pub(crate) fn client_builder(timeout: Duration) -> wreq::ClientBuilder {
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
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[test]
    fn chat_session_key_falls_back_to_prompt_cache_key() {
        let mut headers = HeaderMap::new();
        let key = "codex-session-42";
        let body = serde_json::json!({"prompt_cache_key": key});
        assert_eq!(session_key(&headers, &body), Some(key));
        assert_eq!(session_key(&headers, &serde_json::json!({})), None);
        for invalid in ["", " ", "invalid\nkey"] {
            let body = serde_json::json!({"prompt_cache_key": invalid});
            assert_eq!(session_key(&headers, &body), None);
        }

        headers.insert(SESSION_ID_HEADER, HeaderValue::from_static("opencode"));
        assert_eq!(session_key(&headers, &body), Some("opencode"));
        headers.insert(AFFINITY_HEADER, HeaderValue::from_static("affinity"));
        assert_eq!(session_key(&headers, &body), Some("affinity"));
    }

    #[test]
    fn session_reuses_the_id_until_the_user_count_changes() {
        let mut sessions = Sessions::default();
        let key = Some("session");
        let (first, call_type) = sessions.attribution(key, 1);
        assert_eq!(call_type, "main_call");
        assert_eq!(sessions.attribution(key, 1), (first, "secondary_call"));

        let (second, call_type) = sessions.attribution(key, 2);
        assert!(second > first);
        assert_eq!(call_type, "main_call");
        let (after_rewind, call_type) = sessions.attribution(key, 1);
        assert!(after_rewind > second);
        assert_eq!(call_type, "main_call");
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

    #[tokio::test]
    async fn model_list_preserves_upstream_status_headers_and_body() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap();
        let state = AppState {
            client: build_client(Duration::from_secs(5)),
            python_tls: None,
            upstream_timeout: Duration::from_secs(5),
            api_base: format!("http://{host}/v1"),
            proxy_api_key: None,
            vibe: VibeIdentity::load(),
            sessions: Mutex::default(),
        };
        let body = r#"{"object":"list","data":[{"id":"upstream-model","max_context_length":128000,"capabilities":{"completion_chat":true}}]}"#;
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
            assert_eq!(
                head,
                format!(
                    "GET /v1/models HTTP/1.1\r\n\
                     Host: {host}\r\n\
                     Accept: */*\r\n\
                     Accept-Encoding: gzip, deflate, br, zstd\r\n\
                     Connection: keep-alive\r\n\
                     User-Agent: python-httpx2/2.16.0\r\n\
                     Authorization: Bearer upstream-key\r\n\r\n"
                )
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                 X-Request-Id: upstream-id\r\nConnection: close, x-hop-only\r\nX-Hop-Only: hidden\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        };

        let (response, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(forward_models(&state, "upstream-key"), capture)
        })
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        assert_eq!(response.headers()["x-request-id"], "upstream-id");
        assert!(!response.headers().contains_key(header::CONNECTION));
        assert!(!response.headers().contains_key("x-hop-only"));
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), body.as_bytes());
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
