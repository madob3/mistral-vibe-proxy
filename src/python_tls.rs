//! A loopback relay for TLS to the configured HTTPS API origin.

use std::io;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use axum::http::{HeaderValue, Method, StatusCode, Uri, header};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::time::{Instant, timeout};
use tracing::{info, warn};
use url::{Origin, Position, Url};

use crate::handler::client_builder;

const RELAY: &str = include_str!("python_tls.py");
const STARTUP_TIMEOUT: Duration = Duration::from_secs(3);
const MAX_REDIRECTS: usize = 10;

pub struct PythonTls {
    child: Mutex<Child>,
    origin: Origin,
    address: SocketAddrV4,
    get_client: wreq::Client,
    chat_timeout: Duration,
}

impl PythonTls {
    pub async fn start(api_base: &str, chat_timeout: Duration) -> Option<Self> {
        if std::env::var("VIBE_PROXY_PYTHON_TLS").is_ok_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        }) {
            // Only on when explicitly enabled
        } else {
            // Default off
            return None;
        }

        let url = Url::parse(api_base)
            .ok()
            .filter(|url| url.scheme() == "https")?;
        if ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
            .iter()
            .any(|name| std::env::var_os(name).is_some_and(|value| !value.is_empty()))
        {
            info!("Using native TLS to honor outbound proxy settings");
            return None;
        }

        for executable in ["python3", "python"] {
            match spawn_relay(executable, &url).await {
                Ok((child, address)) => {
                    info!("Using Python TLS for the upstream API");
                    return Some(Self {
                        child: Mutex::new(child),
                        origin: url.origin(),
                        address,
                        get_client: client_builder(chat_timeout).no_proxy().build().ok()?,
                        chat_timeout,
                    });
                }
                Err(error) => {
                    if error.kind() != io::ErrorKind::NotFound {
                        warn!("TLS relay startup with {executable} failed: {error}");
                    }
                }
            }
        }

        warn!("Python TLS relay unavailable, using native TLS");
        None
    }

    fn is_running(&self) -> bool {
        matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }

    pub async fn send(
        relay: Option<&Self>,
        request: wreq::RequestBuilder,
    ) -> Result<wreq::Response, Box<dyn std::error::Error + Send + Sync>> {
        let Some(relay) = relay.filter(|relay| relay.is_running()) else {
            return Ok(request.send().await?);
        };
        let (direct_client, request) = request
            .redirect(wreq::redirect::Policy::none())
            .build_split();
        let mut request = request?;
        let mut url = Url::parse(&request.uri().to_string())?;
        let is_get = request.method() == Method::GET;
        let chat_client;
        let (relay_client, request_timeout) = if is_get {
            (&relay.get_client, Duration::from_secs(5))
        } else {
            // Vibe creates a fresh HTTP client for each completion.
            chat_client = client_builder(relay.chat_timeout).no_proxy().build()?;
            (&chat_client, relay.chat_timeout)
        };
        let deadline = Instant::now() + request_timeout;

        for hops in 0..=MAX_REDIRECTS {
            let mut outgoing = request
                .try_clone()
                .expect("upstream request has a buffered body");
            let client = if url.origin() == relay.origin {
                // The transport address is loopback, but HTTP and redirects
                // still use the upstream origin.
                let authority = &url[Position::BeforeHost..Position::AfterPort];
                outgoing
                    .headers_mut()
                    .insert(header::HOST, HeaderValue::from_str(authority)?);
                let path = request
                    .uri()
                    .path_and_query()
                    .map_or("/", |path| path.as_str());
                *outgoing.uri_mut() = format!("http://{}{path}", relay.address).parse()?;
                relay_client
            } else {
                &direct_client
            };
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or("upstream request timed out")?;
            let response = wreq::RequestBuilder::from_parts(client.clone(), outgoing)
                .timeout(remaining)
                .send()
                .await?;

            let drop_body = match response.status() {
                StatusCode::MOVED_PERMANENTLY | StatusCode::FOUND => {
                    request.method() == Method::POST
                }
                StatusCode::SEE_OTHER => request.method() != Method::HEAD,
                StatusCode::TEMPORARY_REDIRECT | StatusCode::PERMANENT_REDIRECT => false,
                _ => return Ok(response),
            };
            let Some(mut next) = response
                .headers()
                .get(header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .and_then(|location| url.join(location).ok())
            else {
                return Ok(response);
            };
            if hops == MAX_REDIRECTS {
                return Err("too many upstream redirects".into());
            }
            if !matches!(next.scheme(), "http" | "https") {
                return Err("unsupported upstream redirect scheme".into());
            }
            if next.origin() != url.origin() {
                request.headers_mut().remove(header::AUTHORIZATION);
            }
            if drop_body {
                *request.method_mut() = Method::GET;
                *request.body_mut() = None;
                for name in [
                    header::CONTENT_TYPE,
                    header::CONTENT_ENCODING,
                    header::CONTENT_LENGTH,
                    header::TRANSFER_ENCODING,
                ] {
                    request.headers_mut().remove(name);
                }
            }
            next.set_fragment(None);
            *request.uri_mut() = next.as_str().parse::<Uri>()?;
            url = next;
        }
        unreachable!()
    }
}

async fn spawn_relay(executable: &str, url: &Url) -> io::Result<(Child, SocketAddrV4)> {
    let mut child = Command::new(executable)
        .arg("-I")
        .args(["-c", RELAY])
        .arg(url.host_str().unwrap().trim_matches(['[', ']']))
        .arg(url.port_or_known_default().unwrap().to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;

    let mut stdout = BufReader::new(child.stdout.take().unwrap()).take(6);
    let mut line = String::new();
    timeout(STARTUP_TIMEOUT, stdout.read_line(&mut line)).await??;
    let port = line
        .strip_suffix('\n')
        .and_then(|port| port.parse::<u16>().ok())
        .filter(|port| *port != 0)
        .ok_or_else(|| io::Error::other("relay did not report a listening port"))?;
    Ok((child, SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)))
}
