# mistral-vibe-proxy

A small HTTP proxy for Mistral's OpenAI-compatible chat completions and model listing using the key stored by [Mistral Vibe](https://mistral.ai/products/vibe). If `vibe` works on your machine, this proxy works — you don't need to copy a key.

Written in Rust with axum and wreq.

## What it does

- **Vibe mimicry**: chat completions use Vibe's request headers and metadata:
  - `user-agent: mistral-client-python/Mistral-Vibe/<version>` (default `3.2.0`)
  - `x-affinity: <session id>`, shared with the request's `metadata.session_id` for prompt-cache routing
  - a Vibe `metadata` block on `/v1/chat/completions` (`os`, `arch`, `os_version`, `version`, `session_id`, `call_type`, `call_source`, `host_kind`, `message_id`, `agent_entrypoint`, `agent_version`, `client_name`, `client_version`, `terminal_emulator`), mirroring `vibe/core/telemetry/build_metadata.py`
  - `Accept: text/event-stream` / `application/json` following the request's `stream` flag, like the mistralai SDK
  - `Accept-Encoding: gzip, deflate, br, zstd` and `Connection: keep-alive`, with Vibe's HTTP/1.1 header casing and order on chat requests
  - Each upstream chat request uses a fresh HTTP client and connection pool, as Vibe does for each completion. The proxy sends `Connection: keep-alive` and then drops that pool when the response finishes or the stream is dropped. Model listing and discovery share a separate pool.
  - `message_id` stays the same while the number of `user` messages in a session stays the same. A new count gets an `rs-<hex Unix nanoseconds>` ID and `main_call`; follow-ups use `secondary_call`. Override `call_type` with `x-vibe-call-type`.
  - a missing `model` defaults to `mistral-large-4-0` (vibe 3.2.0's active model)
  - a missing `temperature` defaults to `1.0` on `/v1/chat/completions`
  - a missing `reasoning_effort` defaults to `"high"` on `/v1/chat/completions`
- **Request header allowlist**. The proxy copies only `Content-Type` and `Content-Encoding` from client requests. It sets upstream authentication from Vibe's key and applies the affinity and request metadata rules above.
- **Chat request body allowlist**. The proxy forwards only top-level JSON fields used by Vibe or documented for [Mistral chat completions](https://docs.mistral.ai/api/endpoint/chat). It consumes `prompt_cache_key` as a session affinity fallback and removes the field from the upstream body. Requests must contain a JSON object.
- **Key resolution, mirroring `vibe` itself** (env wins, re-read every 60 s):
  1. `MISTRAL_API_KEY` in the proxy's environment
  2. `MISTRAL_API_KEY` in `$VIBE_HOME/.env` (default `~/.vibe/.env`)
  3. OS keyring via `secret-tool`: service `ai.mistral.vibe` (legacy `vibe`), account `MISTRAL_API_KEY`
- **Supported API routes** are `POST /v1/chat/completions` and `GET /v1/models`, with aliases at `/chat/completions` and `/models`. Health checks are served locally at `/`, `/health`, and `/healthz`. Unknown paths return `404` and unsupported methods on known paths return `405`.
- **Model alias mapping**: `model` ids matching Vibe's built-in aliases or `[[models]]` entries in `$VIBE_HOME/config.toml` are rewritten to the provider model name; unknown ids pass through untouched.
- **`/v1/models`** gets model IDs from Mistral's Vibe catalog (`GET /v1/model-catalog?surface=vibe-code`) and merges them with the GitHub discovery catalog and local aliases. It returns an OpenAI `{"object":"list","data":[...]}` response, using the other sources if Mistral's catalog is unavailable.
- **`x-affinity`**: the proxy uses the first available session key from `x-affinity`, `x-opencode-session-id`, or a nonblank `prompt_cache_key` string in the chat request body that can be sent as a header value. It uses the same key for upstream affinity and `metadata.session_id`, and remembers the latest turn for up to 10,000 sessions. Requests without a session key get a fresh affinity ID.
- **Context-overflow rewriting**: upstream `400` responses of the form `Prompt N > M maximum context length` are rewritten into the common `context_length_exceeded` form, so clients (e.g. OpenCode) recognize them and can compact + retry.

## Why mimic Vibe? (API pricing update)

Mistral's billing change taking effect **December 1, 2026**: usage made through
non-Mistral products (third-party coding tools/harnesses) counts towards your
monthly free **API allowance** instead of your Vibe allowance, and the Free
plan no longer includes free API usage. Because this proxy makes third-party
tools present themselves exactly like the `vibe` CLI (user-agent, `x-affinity`,
`metadata`, model ids), their requests count as Vibe usage, not API usage —
your dedicated Vibe allowance keeps covering them.

## Usage

Builds require a C/C++ toolchain, CMake, and libclang for wreq's TLS dependency.

```sh
cargo build --release
./target/release/vibe-proxy
```

Then point any OpenAI-compatible client at `http://127.0.0.1:6933/v1`.

```sh
curl http://127.0.0.1:6933/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"vibe-default","messages":[{"role":"user","content":"hello"}]}'
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIBE_PROXY_HOST` | `127.0.0.1` | Bind address |
| `VIBE_PROXY_PORT` | `6933` | Listen port |
| `VIBE_PROXY_API_BASE` | `https://api.mistral.ai/v1` | Upstream base URL |
| `VIBE_PROXY_TIMEOUT` | `600` | Upstream timeout (seconds) |
| `VIBE_PROXY_API_KEY` | unset | If set, clients must present this key (`Authorization: Bearer` or `x-api-key`) |
| `VIBE_PROXY_VIBE_VERSION` | `3.2.0` | Vibe version reported in the `Mistral-Vibe/<v>` user-agent |
| `VIBE_PROXY_ENTRYPOINT` | `cli` | `metadata.agent_entrypoint` (`cli`, `programmatic`, `acp`, `desktop`) |
| `VIBE_PROXY_CLIENT_NAME` | `vibe_rs` | `metadata.client_name` (interactive CLI); `vibe_programmatic` in headless runs |
| `VIBE_HOME` | `~/.vibe` | Vibe config directory (`.env`, `config.toml`) |
| `MISTRAL_API_KEY` | unset | Overrides keyring/dotenv resolution |

## Credits

Inspired by [thorstenkramm/opencode-mistral-vibe](https://github.com/thorstenkramm/opencode-mistral-vibe), an OpenCode plugin with the same key-handling approach.
