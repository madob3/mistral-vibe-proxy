//! The outbound fingerprint of the Mistral Vibe CLI, so proxied requests look
//! like they came from `vibe` itself.
//!
//! Ground truth is vibe 3.2.7 (public source: github.com/mistralai/mistral-vibe,
//! plus a wire capture of a real headless run):
//!
//! - `user-agent: mistral-client-python/Mistral-Vibe/<version>` on chat requests
//!   (`vibe/utils/http.py::get_user_agent`).
//! - `x-affinity: <session id>` header on chat completions
//!   (`harness/.../vibe/_runtime_config.py::request_headers`), sharing the session id in
//!   the request body's `metadata` for upstream prompt-cache routing.
//! - `metadata` on `/v1/chat/completions`
//!   (`vibe/core/telemetry/build_metadata.py::build_request_metadata`):
//!   `agent_entrypoint`, `agent_version`, `client_name`, `client_version`,
//!   `os`, `arch`, `os_version`, `version`, `terminal_emulator`, `session_id`,
//!   `call_type`, `call_source` ("vibe_code"), `host_kind` ("local"),
//!   `message_id` ("rs-<hex Unix nanoseconds>" for interactive prompts).
//! - `Accept: text/event-stream` when streaming, `application/json` otherwise
//!   (set by the mistralai SDK from the `stream` flag).
//! - httpx's `Accept-Encoding` and `Connection` defaults, with the SDK's
//!   original HTTP/1.1 header spelling and order.
//! - Chat completions borrow a client from a process-shared transport pool
//!   (`harness/.../vibe/_http_pool.py`, since 3.2.1), with a 30-second
//!   keepalive expiry and TCP keepalive probing after 30 seconds, in 10-second
//!   intervals, up to 3 probes.
//! - `mistral-large-4` and `mistral-large-4-0` pick their own sampling since
//!   3.2.5, so their requests carry neither `temperature` nor `top_p`
//!   (`completion_profile/known_models.py` and
//!   `adapters/mistral.py::_sampling`).
//!
//! Clients can override per request with `x-vibe-*` headers (see `README`);
//! those, and `x-opencode-*` companions, never reach upstream.

use std::io::{self, Write};

use serde::Serialize;
use serde_json::{Map, Serializer, Value, ser::Formatter};
use wreq::header::OrigHeaderMap;

pub const HTTPX_ACCEPT_ENCODING: &str = "gzip, deflate, br, zstd";
pub const HTTPX_USER_AGENT: &str = "python-httpx2/2.16.0";

pub fn chat_header_order() -> OrigHeaderMap {
    let mut header_order = OrigHeaderMap::new();
    for name in [
        "Host",
        "Accept-Encoding",
        "Connection",
        "Accept",
        "user-agent",
        "Authorization",
        "content-type",
        "x-affinity",
        "Content-Length",
    ] {
        header_order.insert(name);
    }

    header_order
}

pub fn encode_chat_request(body: &Value) -> serde_json::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    body.serialize(&mut Serializer::with_formatter(&mut bytes, AsciiJson))?;
    Ok(bytes)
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

/// Vibe version reported upstream (`Mistral-Vibe/<version>`).
pub const DEFAULT_VIBE_VERSION: &str = "3.2.7";

/// The interactive CLI's client identity (`vibe/cli-rust/src/startup/mod.rs`).
pub const DEFAULT_ENTRYPOINT: &str = "cli";
pub const DEFAULT_CLIENT_NAME: &str = "vibe_rs";
pub const DEFAULT_TERMINAL_EMULATOR: &str = "unknown";

/// Static identity of this proxy as seen by the upstream API.
#[derive(Clone)]
pub struct VibeIdentity {
    pub version: String,
    pub entrypoint: String,
    pub client_name: String,
    pub terminal_emulator: String,
    os: &'static str,
    arch: String,
    os_version: Option<String>,
}

impl VibeIdentity {
    pub fn load() -> Self {
        let version = env_or("VIBE_PROXY_VIBE_VERSION", DEFAULT_VIBE_VERSION);
        let entrypoint = env_or("VIBE_PROXY_ENTRYPOINT", DEFAULT_ENTRYPOINT);
        let client_name = env_or("VIBE_PROXY_CLIENT_NAME", DEFAULT_CLIENT_NAME);
        let terminal_emulator = env_or("VIBE_PROXY_TERMINAL_EMULATOR", DEFAULT_TERMINAL_EMULATOR);
        VibeIdentity {
            version,
            entrypoint,
            client_name,
            terminal_emulator,
            os: os_id(),
            arch: std::env::consts::ARCH.to_ascii_lowercase(),
            os_version: detect_os_version(),
        }
    }

    /// The UA vibe's mistral-backend requests carry.
    pub fn user_agent(&self) -> String {
        format!("mistral-client-python/Mistral-Vibe/{}", self.version)
    }

    /// The `metadata` block vibe attaches to every chat completion
    /// (`build_request_metadata`; `None` fields are omitted upstream too).
    pub fn request_metadata(&self, session_id: &str, call_type: &str, message_id: &str) -> Value {
        let mut m = Map::new();
        m.insert(
            "agent_entrypoint".into(),
            Value::String(self.entrypoint.clone()),
        );
        m.insert("agent_version".into(), Value::String(self.version.clone()));
        m.insert(
            "client_name".into(),
            Value::String(self.client_name.clone()),
        );
        m.insert("client_version".into(), Value::String(self.version.clone()));
        m.insert("os".into(), Value::String(self.os.to_string()));
        m.insert("arch".into(), Value::String(self.arch.clone()));
        if let Some(v) = &self.os_version {
            m.insert("os_version".into(), Value::String(v.clone()));
        }
        m.insert("version".into(), Value::String(self.version.clone()));
        m.insert(
            "terminal_emulator".into(),
            Value::String(self.terminal_emulator.clone()),
        );
        m.insert("session_id".into(), Value::String(session_id.into()));
        m.insert("call_type".into(), Value::String(call_type.into()));
        m.insert("call_source".into(), Value::String("vibe_code".into()));
        m.insert("host_kind".into(), Value::String("local".into()));
        m.insert("message_id".into(), Value::String(message_id.into()));
        Value::Object(m)
    }
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

/// vibe's `get_platform_id`: canonical lowercase id, `win32` mapped to
/// `windows`.
fn os_id() -> &'static str {
    match std::env::consts::OS {
        "windows" => "windows",
        "macos" => "darwin",
        other => other,
    }
}

/// vibe's `get_platform_version`: `/etc/os-release`'s `VERSION_ID` on Linux,
/// `sw_vers -productVersion` on macOS, else the kernel release.
fn detect_os_version() -> Option<String> {
    match std::env::consts::OS {
        "linux" => os_release_version_id().or_else(|| read_file("/proc/sys/kernel/osrelease")),
        "macos" => {
            let out = std::process::Command::new("sw_vers")
                .arg("-productVersion")
                .output()
                .ok()?;
            let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if v.is_empty() { None } else { Some(v) }
        }
        _ => None,
    }
}

fn os_release_version_id() -> Option<String> {
    let raw = read_file("/etc/os-release")?;
    for line in raw.lines() {
        if let Some(v) = line.strip_prefix("VERSION_ID=") {
            let v = v.trim().trim_matches('"');
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    None
}

fn read_file(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_agent_matches_vibe_format() {
        let id = VibeIdentity {
            version: "3.2.0".into(),
            entrypoint: "cli".into(),
            client_name: "vibe_rs".into(),
            terminal_emulator: "unknown".into(),
            os: "linux",
            arch: "x86_64".into(),
            os_version: Some("13".into()),
        };
        assert_eq!(id.user_agent(), "mistral-client-python/Mistral-Vibe/3.2.0");
    }

    #[test]
    fn metadata_has_all_wire_fields() {
        let id = VibeIdentity {
            version: "3.2.0".into(),
            entrypoint: "cli".into(),
            client_name: "vibe_rs".into(),
            terminal_emulator: "unknown".into(),
            os: "linux",
            arch: "x86_64".into(),
            os_version: Some("13".into()),
        };
        let m = id.request_metadata("sess-1", "main_call", "rs-abc");
        assert_eq!(m["agent_entrypoint"], "cli");
        assert_eq!(m["client_name"], "vibe_rs");
        assert_eq!(m["os"], "linux");
        assert_eq!(m["arch"], "x86_64");
        assert_eq!(m["os_version"], "13");
        assert_eq!(m["version"], "3.2.0");
        assert_eq!(m["session_id"], "sess-1");
        assert_eq!(m["call_type"], "main_call");
        assert_eq!(m["call_source"], "vibe_code");
        assert_eq!(m["host_kind"], "local");
        assert_eq!(m["message_id"], "rs-abc");
    }

    #[test]
    fn os_version_omitted_when_unknown() {
        let id = VibeIdentity {
            version: "3.2.0".into(),
            entrypoint: "cli".into(),
            client_name: "vibe_rs".into(),
            terminal_emulator: "unknown".into(),
            os: "linux",
            arch: "x86_64".into(),
            os_version: None,
        };
        let m = id.request_metadata("s", "main_call", "m");
        assert!(m.get("os_version").is_none());
    }
}
