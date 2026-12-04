//! Transparent proxying to Mistral's OpenAI-compatible API.
//!
//! Upstream requests use the key Vibe stores and an allowlist of client
//! headers. Model ids that match a Vibe alias in `$VIBE_HOME/config.toml`
//! are mapped onto the provider model name, and `/v1/models` merges Vibe's
//! aliases into the upstream list.
//!
//! Additional features:
//! - Forwards x-affinity header (or uses a generated session ID) for Mistral's prompt cache
//! - Rewrites Mistral's context overflow errors to OpenCode-compatible format

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use lru::LruCache;
use serde_json::Value;
use tracing::{info, warn};
use uuid::Uuid;

use crate::chat_body;
use crate::key;
use crate::models::{ModelRegistry, DEFAULT_MODEL_NAME};
use crate::normalize;
use crate::overflow::rewrite_overflow_response;
use crate::vibe::{self, VibeIdentity};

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
    /// Shared client for model discovery and other non-chat requests.
    pub client: wreq::Client,
    pub upstream_timeout: Duration,
    /// Upstream base, e.g. `https://api.mistral.ai/v1` (no trailing slash).
    pub api_base: String,
    /// Optional key clients must present to the proxy itself.
    pub proxy_api_key: Option<String>,
    pub models: ModelRegistry,
    /// URL of a remotely scraped `models.json` catalog merged into
    /// `/v1/models`; empty disables remote discovery.
    pub discovery_url: Option<String>,
    /// Cached `{ttl, ids}` from the last successful discovery fetch.
    pub discovery_cache: Mutex<Option<(std::time::Instant, Vec<String>)>>,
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

fn session_key<'a>(headers: &'a HeaderMap, chat: Option<&'a Value>) -> Option<&'a str> {
    [AFFINITY_HEADER, SESSION_ID_HEADER]
        .into_iter()
        .filter_map(|name| headers.get(name)?.to_str().ok())
        .find(|value| !value.trim().is_empty())
        .or_else(|| {
            let key = chat?.get("prompt_cache_key")?.as_str()?;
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

/// Local path -> upstream path. A `/v1` prefix is stripped so `/v1/models`,
/// `/models`, `/v1/chat/completions` and `/chat/completions` all map onto the
/// same upstream route under `api_base` (which already ends in `/v1`).
fn upstream_path(path: &str) -> &str {
    let p = path.trim_start_matches('/');
    p.strip_prefix("v1/").unwrap_or(p)
}

/// Rewrite the `model` field of a chat/completions request body: Vibe aliases
/// map onto the provider model name, a missing `model` gets vibe's default,
/// and everything else passes through untouched (unknown Mistral ids stay
/// valid).
fn map_request_model(models: &ModelRegistry, body: &mut Value) {
    if let Some(obj) = body.as_object_mut() {
        match obj.get("model").and_then(|m| m.as_str()) {
            Some(model) if model != "vibe-default" => {
                let resolved = models.resolve(model);
                if resolved != model {
                    obj.insert("model".to_string(), Value::String(resolved));
                }
            }
            _ => {
                obj.insert(
                    "model".to_string(),
                    Value::String(DEFAULT_MODEL_NAME.to_string()),
                );
            }
        }
    }
}

/// How long a successful remote-discovery fetch is trusted.
const DISCOVERY_TTL: Duration = Duration::from_secs(60);

/// Merge the upstream Vibe catalog with model ids discovered from the
/// community-scraped `mistral-models` catalog and the proxy's own registry,
/// always returning the OpenAI `{"object": "list", "data": [...]}` shape.
async fn list_models(state: &AppState, headers: &HeaderMap) -> Response {
    if let Err(resp) = check_auth(state, headers) {
        return *resp;
    }

    let mut data: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    if let Some(key) = key::resolve_api_key() {
        for id in catalog_ids(&state.client, &state.api_base, &key).await {
            push_model(&mut data, &mut seen, &id, "mistralai");
        }
    }

    // Discovery cache: ids scraped from docs.mistral.ai by the
    // mistral-models project, so partner models show up before the API
    // itself lists them.
    for id in discovered_ids(state).await {
        push_model(&mut data, &mut seen, &id, "mistral-models");
    }

    // Local registry last, so config aliases always resolve in listings.
    for id in &state.models.ids {
        push_model(&mut data, &mut seen, id, "mistral-vibe");
    }

    Json(serde_json::json!({ "object": "list", "data": data })).into_response()
}

/// Fetch the IDs needed for the OpenAI model listing from Vibe's catalog.
async fn catalog_ids(client: &wreq::Client, api_base: &str, key: &str) -> Vec<String> {
    #[derive(serde::Deserialize)]
    struct Catalog {
        models: Vec<Value>,
    }

    let response = match vibe::model_catalog_request(client, api_base, key)
        .send()
        .await
    {
        Ok(response) if response.status().is_success() => response,
        Ok(response) => {
            warn!("upstream /model-catalog returned {}", response.status());
            return Vec::new();
        }
        Err(error) => {
            warn!("upstream /model-catalog request failed: {error}");
            return Vec::new();
        }
    };

    let catalog = match response.json::<Catalog>().await {
        Ok(catalog) => catalog,
        Err(error) => {
            warn!("upstream /model-catalog response could not be parsed: {error}");
            return Vec::new();
        }
    };
    catalog
        .models
        .iter()
        .filter_map(|model| {
            let id = model.get("id")?.as_str()?;
            let label = model.get("label")?.as_str()?;
            (!id.is_empty() && !label.is_empty()).then(|| id.to_owned())
        })
        .collect()
}

/// Insert `id` into the listing unless it is already present.
fn push_model(data: &mut Vec<Value>, seen: &mut Vec<String>, id: &str, owned_by: &str) {
    if seen.iter().any(|k| k == id) {
        return;
    }
    seen.push(id.to_string());
    data.push(serde_json::json!({
        "id": id,
        "object": "model",
        "owned_by": owned_by,
    }));
}

/// Model ids from the remote discovery catalog, served from the cache when
/// fresh and refreshed otherwise. Failures fall back to the last known list.
async fn discovered_ids(state: &AppState) -> Vec<String> {
    let Some(url) = state.discovery_url.as_deref() else {
        return Vec::new();
    };
    {
        let cache = state.discovery_cache.lock().unwrap();
        if let Some((at, ids)) = cache.as_ref() {
            if at.elapsed() < DISCOVERY_TTL {
                return ids.clone();
            }
        }
    }
    match state.client.get(url).send().await {
        Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
            Ok(doc) => {
                let ids: Vec<String> = doc["models"]
                    .as_array()
                    .map(|models| {
                        models
                            .iter()
                            .filter_map(|m| m.get("api_ids").and_then(|a| a.as_array()))
                            .flat_map(|ids| {
                                ids.iter().filter_map(|i| i.as_str()).map(str::to_string)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let mut cache = state.discovery_cache.lock().unwrap();
                *cache = Some((std::time::Instant::now(), ids.clone()));
                ids
            }
            Err(e) => {
                warn!("discovery parse failed for {url}: {e}");
                cached_ids(state)
            }
        },
        Ok(resp) => {
            warn!("discovery fetch {url} returned {}", resp.status());
            cached_ids(state)
        }
        Err(e) => {
            warn!("discovery fetch {url} failed: {e}");
            cached_ids(state)
        }
    }
}

/// The last successfully discovered ids, if any.
fn cached_ids(state: &AppState) -> Vec<String> {
    state
        .discovery_cache
        .lock()
        .unwrap()
        .as_ref()
        .map(|(_, ids)| ids.clone())
        .unwrap_or_default()
}

/// The transparent forwarder for every other route.
async fn forward(
    state: &AppState,
    method: Method,
    path: String,
    query: Option<String>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    if let Err(resp) = check_auth(state, &headers) {
        return *resp;
    }
    let Some(key) = key::resolve_api_key() else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "no Mistral API key available; run `vibe --setup` first".to_string(),
            "server_error",
        );
    };

    let route = upstream_path(&path);
    let mut url = format!("{}/{}", state.api_base, route);
    if let Some(q) = query.as_deref().filter(|q| !q.is_empty()) {
        url.push('?');
        url.push_str(q);
    }

    // Model mapping and vibe metadata apply only to the completion endpoints.
    // `route` has no leading slash (see `upstream_path`).
    let is_chat_completions = route == "chat/completions";
    let parsed: Option<Value> = serde_json::from_slice::<Value>(&body)
        .ok()
        .filter(|v| v.is_object());
    let (model, stream_requested) = parsed
        .as_ref()
        .map(|v| {
            (
                v.get("model").and_then(|m| m.as_str()).map(str::to_string),
                v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false),
            )
        })
        .unwrap_or((None, false));

    // Session affinity, shared by the x-affinity header and the body's
    // metadata.session_id, exactly like vibe routes one session's requests.
    let downstream_key =
        session_key(&headers, parsed.as_ref().filter(|_| is_chat_completions)).map(str::to_owned);
    let affinity_value = downstream_key
        .clone()
        .unwrap_or_else(|| Uuid::new_v4().to_string());

    let body: axum::body::Bytes = if route.ends_with("/completions") {
        match parsed {
            Some(mut v) => {
                map_request_model(&state.models, &mut v);
                if is_chat_completions {
                    let user_count = v
                        .get("messages")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter(|message| {
                            message.get("role").and_then(Value::as_str) == Some("user")
                        })
                        .count();
                    let (timestamp, default_call_type) = state
                        .sessions
                        .lock()
                        .unwrap()
                        .attribution(downstream_key.as_deref(), user_count);
                    normalize::normalize_request(&mut v);
                    let call_type = headers
                        .get(CALL_TYPE_HEADER)
                        .and_then(|v| v.to_str().ok())
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or(default_call_type);
                    let message_id = format!("rs-{timestamp:x}");
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "metadata".to_string(),
                            state
                                .vibe
                                .request_metadata(&affinity_value, call_type, &message_id),
                        );
                    }
                    chat_body::encode(&mut v)
                } else {
                    serde_json::to_vec(&v)
                }
                .map(axum::body::Bytes::from)
                .unwrap_or(body)
            }
            None => body,
        }
    } else {
        body
    };
    info!(
        "proxy request: {} /{}{} (model: {}, stream: {})",
        method,
        route,
        if stream_requested { " [stream]" } else { "" },
        model.as_deref().unwrap_or("-"),
        stream_requested
    );

    // Vibe opens a new client for each completion, even with HTTP keep-alive.
    let chat_client = is_chat_completions.then(|| build_client(state.upstream_timeout));
    let client = chat_client.as_ref().unwrap_or(&state.client);
    let request = client.request(method, &url).bearer_auth(&key);
    let request = sanitize_request_headers(request, &headers)
        .header(AFFINITY_HEADER, &affinity_value)
        .header(header::USER_AGENT, state.vibe.user_agent());
    let request = if is_chat_completions {
        chat_request(request, &headers, stream_requested)
    } else {
        request
    };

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
    if is_chat_completions {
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
        return response.body(Body::from_stream(stream)).unwrap();
    }

    // Non-chat responses pass through untouched.
    response
        .body(Body::from_stream(upstream_resp.bytes_stream()))
        .unwrap()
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

/// Axum extractor glue for forwarded routes.
pub async fn proxy_any(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let query = parts.uri.query().map(str::to_string);
    let headers = parts.headers.clone();
    let bytes = match axum::body::to_bytes(body, usize::MAX).await {
        Ok(b) => b,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("failed to read request body: {e}"),
                "invalid_request_error",
            )
        }
    };
    forward(&state, parts.method, path, query, headers, bytes).await
}

/// /v1/models with Vibe aliases merged in.
pub async fn models_route(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    list_models(&state, &headers).await
}

pub fn build_client(timeout: Duration) -> wreq::Client {
    wreq::Client::builder()
        .http1_only()
        .default_headers(HeaderMap::from_iter([(
            header::ACCEPT,
            HeaderValue::from_static("*/*"),
        )]))
        .redirect(wreq::redirect::Policy::limited(10))
        .no_gzip()
        .no_deflate()
        .no_brotli()
        .no_zstd()
        .timeout(timeout)
        .connect_timeout(Duration::from_secs(30))
        .build()
        .expect("failed to build HTTP client")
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
        assert_eq!(session_key(&headers, Some(&body)), Some(key));
        assert_eq!(session_key(&headers, None), None);
        for invalid in ["", " ", "invalid\nkey"] {
            let body = serde_json::json!({"prompt_cache_key": invalid});
            assert_eq!(session_key(&headers, Some(&body)), None);
        }

        headers.insert(SESSION_ID_HEADER, HeaderValue::from_static("opencode"));
        assert_eq!(session_key(&headers, Some(&body)), Some("opencode"));
        headers.insert(AFFINITY_HEADER, HeaderValue::from_static("affinity"));
        assert_eq!(session_key(&headers, Some(&body)), Some("affinity"));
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
    async fn model_catalog_request_matches_vibe_and_reads_model_ids() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap();
        let client = build_client(Duration::from_secs(5));
        let api_base = format!("http://{host}/v1");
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
                    "GET /v1/model-catalog?surface=vibe-code HTTP/1.1\r\n\
                     Host: {host}\r\n\
                     Accept: */*\r\n\
                     Accept-Encoding: gzip, deflate, br, zstd\r\n\
                     Connection: keep-alive\r\n\
                     User-Agent: python-httpx2/2.16.0\r\n\
                     Authorization: Bearer upstream-key\r\n\r\n"
                )
            );
            let body = r#"{"models":[{"id":"catalog-model","label":"Catalog Model"},{"id":"missing-label"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        };

        let (ids, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(catalog_ids(&client, &api_base, "upstream-key"), capture)
        })
        .await
        .unwrap();
        assert_eq!(ids, ["catalog-model"]);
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
        assert!(upstream
            .get_all(header::CONTENT_ENCODING)
            .iter()
            .eq(["gzip", "br"]));
    }
}
