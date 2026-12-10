//! Model discovery using Mistral's model list and Vibe catalog.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use tracing::warn;
use wreq::header::OrigHeaderMap;

use crate::handler::{AppState, check_auth, openai_error};
use crate::key;
use crate::python_tls::PythonTls;
use crate::vibe::{HTTPX_ACCEPT_ENCODING, HTTPX_USER_AGENT};

pub async fn models_route(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    handle_models(&state, &headers, true).await
}

pub async fn novibe_models_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    handle_models(&state, &headers, false).await
}

async fn handle_models(
    state: &AppState,
    headers: &HeaderMap,
    filter_vibe_catalog: bool,
) -> Response {
    if let Err(resp) = check_auth(state, headers) {
        return *resp;
    }
    let Some(key) = key::resolve_api_key() else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "no Mistral API key available; run `vibe --setup` first".to_string(),
            "server_error",
        );
    };
    forward_models(state, &key, filter_vibe_catalog).await
}

async fn forward_models(state: &AppState, key: &str, filter_vibe_catalog: bool) -> Response {
    let url = format!("{}/models", state.api_base);
    let request = model_list_request(&state.client, &url, key);
    let models_response = async {
        let response = PythonTls::send(state.python_tls.as_ref(), request).await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.bytes().await?;
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>((status, headers, body))
    };
    let catalog_response = async {
        if filter_vibe_catalog {
            Some(fetch_catalog_ids(state, key).await)
        } else {
            None
        }
    };
    let (upstream, catalog_ids) = tokio::join!(models_response, catalog_response);
    let (status, mut headers, body) = match upstream {
        Ok(parts) => parts,
        Err(error) => {
            warn!("upstream /models request failed: {error}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "Mistral model list request failed".to_string(),
                "server_error",
            );
        }
    };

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

    if !status.is_success() {
        return (status, headers, body).into_response();
    }

    let Some(catalog_ids) = catalog_ids else {
        return (status, headers, body).into_response();
    };
    let catalog_ids = match catalog_ids {
        Ok(ids) => ids,
        Err(error) => {
            warn!("upstream /model-catalog request failed: {error}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "Mistral model catalog request failed".to_string(),
                "server_error",
            );
        }
    };
    let mut listing = match serde_json::from_slice::<Value>(&body) {
        Ok(listing) => listing,
        Err(error) => {
            warn!("could not read upstream /models response: {error}");
            return openai_error(
                StatusCode::BAD_GATEWAY,
                "Invalid Mistral model list response".to_string(),
                "server_error",
            );
        }
    };
    let Some(models) = listing.get_mut("data").and_then(Value::as_array_mut) else {
        return openai_error(
            StatusCode::BAD_GATEWAY,
            "Invalid Mistral model list response".to_string(),
            "server_error",
        );
    };
    models.retain(|model| {
        model
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| catalog_ids.contains(id))
    });

    // The filtered JSON has its own encoding, length, and cache validators.
    for name in [
        "accept-ranges",
        "content-digest",
        "content-encoding",
        "content-length",
        "content-md5",
        "content-range",
        "digest",
        "etag",
        "last-modified",
        "repr-digest",
    ] {
        headers.remove(name);
    }
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    (status, headers, Json(listing)).into_response()
}

async fn fetch_catalog_ids(
    state: &AppState,
    key: &str,
) -> Result<HashSet<String>, Box<dyn std::error::Error + Send + Sync>> {
    #[derive(serde::Deserialize)]
    struct Catalog {
        models: Vec<Value>,
    }

    let url = format!("{}/model-catalog?surface=vibe-code", state.api_base);
    let request = model_list_request(&state.client, &url, key);
    let catalog = PythonTls::send(state.python_tls.as_ref(), request)
        .await?
        .error_for_status()?
        .json::<Catalog>()
        .await?;
    Ok(catalog
        .models
        .iter()
        .filter_map(|model| model.get("id")?.as_str())
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
        .collect())
}

fn model_list_request(client: &wreq::Client, url: &str, key: &str) -> wreq::RequestBuilder {
    let mut header_order = OrigHeaderMap::new();
    for name in [
        "Host",
        "Accept",
        "Accept-Encoding",
        "Connection",
        "User-Agent",
        "Authorization",
    ] {
        header_order.insert(name);
    }

    client
        .get(url)
        .orig_headers(header_order)
        .timeout(Duration::from_secs(5))
        .gzip(true)
        .deflate(true)
        .brotli(true)
        .zstd(true)
        .header(header::ACCEPT, "*/*")
        .header(header::ACCEPT_ENCODING, HTTPX_ACCEPT_ENCODING)
        .header(header::CONNECTION, "keep-alive")
        .header(header::USER_AGENT, HTTPX_USER_AGENT)
        .bearer_auth(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use crate::handler::build_client;
    use crate::session::Sessions;
    use crate::vibe::VibeIdentity;

    #[tokio::test]
    async fn model_list_filters_by_catalog_only_in_vibe_mode() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let host = listener.local_addr().unwrap();
        let state = AppState {
            client: build_client(Duration::from_secs(5)),
            python_tls: None,
            upstream_timeout: Duration::from_secs(5),
            api_base: format!("http://{host}/v1"),
            proxy_api_key: None,
            vibe: VibeIdentity::load(),
            sessions: Sessions::new().unwrap(),
            novibe_sessions: Sessions::new().unwrap(),
        };
        let first_model = serde_json::json!({
            "id": "upstream-model",
            "max_context_length": 128000,
            "capabilities": {"completion_chat": true},
        });
        let second_model = serde_json::json!({"id": "second-model", "owned_by": "mistralai"});
        let models_body = serde_json::json!({
            "object": "list",
            "data": [first_model, {"id": "models-only"}, second_model],
            "extra": "preserved",
        })
        .to_string();
        let catalog_body =
            r#"{"models":[{"id":"second-model"},{"id":"catalog-only"},{"id":"upstream-model"}]}"#;
        let capture = async |expected_requests| {
            let mut paths = HashSet::new();
            for _ in 0..expected_requests {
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
                let request_line = head.lines().next().unwrap();
                let body = match request_line {
                    "GET /v1/models HTTP/1.1" => models_body.as_str(),
                    "GET /v1/model-catalog?surface=vibe-code HTTP/1.1" => catalog_body,
                    _ => panic!("unexpected request: {request_line}"),
                };
                assert!(paths.insert(request_line.to_owned()));
                assert_eq!(
                    head,
                    format!(
                        "{request_line}\r\n\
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
                     X-Request-Id: upstream-id\r\nETag: \"unfiltered\"\r\n\
                     Connection: close, x-hop-only\r\nX-Hop-Only: hidden\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
            paths
        };

        let (response, _) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(forward_models(&state, "upstream-key", true), capture(2))
        })
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        assert_eq!(response.headers()["x-request-id"], "upstream-id");
        assert!(!response.headers().contains_key(header::CONNECTION));
        assert!(!response.headers().contains_key(header::ETAG));
        assert!(!response.headers().contains_key("x-hop-only"));
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap(),
            serde_json::json!({
                "object": "list",
                "data": [first_model, second_model],
                "extra": "preserved",
            })
        );

        let (response, paths) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(forward_models(&state, "upstream-key", false), capture(1))
        })
        .await
        .unwrap();
        assert_eq!(paths, HashSet::from(["GET /v1/models HTTP/1.1".to_owned()]));
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[header::ETAG], "\"unfiltered\"");
        assert!(!response.headers().contains_key("x-hop-only"));
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), models_body.as_bytes());
    }
}
