mod handler;
mod key;
mod model;
mod overflow;
mod python_tls;
mod sanitize;
mod session;
mod transform;
mod vibe;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::routing::{get, post};
use tracing::info;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use crate::handler::{AppState, build_client};
use crate::python_tls::PythonTls;
use crate::session::Sessions;
use crate::vibe::VibeIdentity;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "vibe_proxy=info".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    let host = std::env::var("VIBE_PROXY_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = std::env::var("VIBE_PROXY_PORT")
        .unwrap_or_else(|_| "6933".to_string())
        .parse()
        .expect("Valid port number");
    let timeout = Duration::from_secs(
        std::env::var("VIBE_PROXY_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(600),
    );
    let api_base = std::env::var("VIBE_PROXY_API_BASE")
        .ok()
        .map(|s| s.trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://api.mistral.ai/v1".to_string());
    let proxy_api_key = std::env::var("VIBE_PROXY_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let vibe_identity = VibeIdentity::load();
    info!(
        "vibe identity: {} (entrypoint: {}, client: {})",
        vibe_identity.user_agent(),
        vibe_identity.entrypoint,
        vibe_identity.client_name
    );
    let state = Arc::new(AppState {
        client: build_client(timeout),
        python_tls: PythonTls::start(&api_base, timeout).await,
        upstream_timeout: timeout,
        api_base,
        proxy_api_key,
        vibe: vibe_identity,
        sessions: Sessions::new()?,
        novibe_sessions: Sessions::new()?,
    });
    let attribution_state = Arc::clone(&state);
    tokio::spawn(async move {
        tokio::join!(
            attribution_state.sessions.expire_history_periodically(),
            attribution_state
                .novibe_sessions
                .expire_history_periodically(),
        );
    });

    info!(
        "Starting Vibe OpenAI proxy on {}:{} -> {} (auth: {}, timeout: {}s)",
        host,
        port,
        state.api_base,
        if state.proxy_api_key.is_some() {
            "on"
        } else {
            "off"
        },
        timeout.as_secs()
    );

    let app = Router::new()
        .route("/", get(handler::health))
        .route("/healthz", get(handler::health))
        .route("/health", get(handler::health))
        .route("/v1/models", get(model::models_route))
        .route("/models", get(model::models_route))
        .route("/v1/chat/completions", post(handler::chat_completions))
        .route("/chat/completions", post(handler::chat_completions))
        .nest(
            "/novibe",
            Router::new()
                .route("/v1/models", get(model::novibe_models_route))
                .route("/models", get(model::novibe_models_route))
                .route(
                    "/v1/chat/completions",
                    post(handler::novibe_chat_completions),
                )
                .route("/chat/completions", post(handler::novibe_chat_completions)),
        )
        .with_state(state);

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    info!("Vibe proxy listening on http://{addr}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    info!("Vibe proxy server stopped.");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install signal handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
