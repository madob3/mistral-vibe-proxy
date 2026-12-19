# mistral-vibe-proxy

A small HTTP proxy for Mistral's OpenAI-compatible chat completions and model listing using the key stored by [Mistral Vibe](https://mistral.ai/products/vibe). If `vibe` works on your machine, this proxy works — you don't need to copy a key.

Written in Rust with axum and wreq.

## What it does

- **Vibe mimicry**: chat completions use Vibe's request headers and metadata:
  - `user-agent: mistral-client-python/Mistral-Vibe/<version>` (default `3.2.7`)
  - `x-affinity: <session id>`, shared with the request's `metadata.session_id` for prompt-cache routing
  - a Vibe `metadata` block on `/v1/chat/completions` (`os`, `arch`, `os_version`, `version`, `session_id`, `call_type`, `call_source`, `host_kind`, `message_id`, `agent_entrypoint`, `agent_version`, `client_name`, `client_version`, `terminal_emulator`), mirroring `vibe/core/telemetry/build_metadata.py`
  - `Accept: text/event-stream` / `application/json` following the request's `stream` flag, like the mistralai SDK
  - `Accept-Encoding: gzip, deflate, br, zstd` and `Connection: keep-alive`, with Vibe's HTTP/1.1 header casing and order on chat requests
  - Upstream chat requests borrow from a shared client pool, as Vibe does since 3.2.1. The proxy sends `Connection: keep-alive` and keeps pooled connections for up to 30 seconds, with TCP keepalive probing after 30 seconds, in 10-second intervals, up to 3 probes. Model listing uses a separate pool.
  - The proxy uses keyed BLAKE3 on the ordered, sanitized history through the last `user` message. A cache hit reuses the turn ID with `secondary_call`. A new turn gets an `rs-<hex Unix nanoseconds>` ID and `main_call`. If the history through the second-to-last `user` message matches, the proxy moves that entry to the new digest and carries its generated affinity forward. Override `call_type` with `x-vibe-call-type`.
  - The history cache holds up to 10,000 digests with their turn IDs and generated affinities in memory, with a 15-minute idle timeout and a new random key on each startup. Requests without a `user` message skip history matching. Independent chats with identical prefixes can share a turn ID and, without an explicit session key, an affinity.
  - a missing `model` defaults to `mistral-large-4-0` (vibe 3.2.7's active model)
  - a missing `temperature` defaults to `1.0` on `/v1/chat/completions`, except for `mistral-large-4` and `mistral-large-4-0`, which pick their own sampling since vibe 3.2.5 and send neither `temperature` nor `top_p`
  - a missing `reasoning_effort` defaults to `"high"` on `/v1/chat/completions`
  - `max_completion_tokens` supplies `max_tokens` when the client omits `max_tokens`
- **Request header allowlist**. The proxy copies only `Content-Type` and `Content-Encoding` from client requests. It sets upstream authentication from Vibe's key and applies the affinity and request metadata rules above.
- **Chat request body allowlist**. The proxy parses a JSON object, applies request transformations, then sanitizes it against an ordered schema based on [Mistral chat completions](https://docs.mistral.ai/api/endpoint/chat) and Vibe's SDK. The schema applies to nested API objects and preserves caller-defined tool arguments, metadata, and JSON schemas. The proxy consumes `prompt_cache_key` as a session affinity fallback before sanitization.
- **Key resolution, mirroring `vibe` itself** (env wins, re-read every 60 s):
  1. `MISTRAL_API_KEY` in the proxy's environment
  2. `MISTRAL_API_KEY` in `$VIBE_HOME/.env` (default `~/.vibe/.env`)
  3. OS keyring via `secret-tool`: service `ai.mistral.vibe` (legacy `vibe`), account `MISTRAL_API_KEY`
- **Supported API routes** are `POST /v1/chat/completions` and `GET /v1/models`, with aliases at `/chat/completions` and `/models`. Health checks are served locally at `/`, `/health`, and `/healthz`. Unknown paths return `404` and unsupported methods on known paths return `405`.
- **`/v1/models`** keeps the entries from Mistral's `GET /v1/models` whose IDs appear in `GET /v1/model-catalog?surface=vibe-code`. Matching entries retain their full metadata and original order. If the catalog is unavailable, the proxy returns `502`.
- **Chat model IDs** are sent to Mistral as supplied.
- **`x-affinity`**: the proxy uses the first available session key from `x-affinity`, `x-opencode-session-id`, or a nonblank `prompt_cache_key` string in the chat request body that can be sent as a header value. For requests without a session key, the proxy reuses the generated affinity found by history matching or generates a fresh one. The upstream `x-affinity` header and `metadata.session_id` carry the same value.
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
To omit Vibe billing attribution from chat requests, use
`http://127.0.0.1:6933/novibe/v1`. Chats on this prefix omit the top-level
`metadata` field and use `python-httpx2/2.16.0` as the user agent.
They use the same `x-affinity` rules with a separate session cache.
Model discovery under the prefix returns Mistral's full model list without querying the Vibe catalog.

```sh
curl http://127.0.0.1:6933/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-large-4-0","messages":[{"role":"user","content":"hello"}]}'
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `VIBE_PROXY_HOST` | `127.0.0.1` | Bind address |
| `VIBE_PROXY_PORT` | `6933` | Listen port |
| `VIBE_PROXY_API_BASE` | `https://api.mistral.ai/v1` | Upstream base URL |
| `VIBE_PROXY_TIMEOUT` | `600` | Upstream timeout (seconds) |
| `VIBE_PROXY_API_KEY` | unset | If set, clients must present this key (`Authorization: Bearer` or `x-api-key`) |
| `VIBE_PROXY_VIBE_VERSION` | `3.2.7` | Vibe version reported in the `Mistral-Vibe/<v>` user-agent |
| `VIBE_PROXY_ENTRYPOINT` | `cli` | `metadata.agent_entrypoint` (`cli`, `programmatic`, `acp`, `desktop`) |
| `VIBE_PROXY_CLIENT_NAME` | `vibe_rs` | `metadata.client_name` (interactive CLI); `vibe_programmatic` in headless runs |
| `VIBE_HOME` | `~/.vibe` | Vibe directory containing `.env` |
| `MISTRAL_API_KEY` | unset | Overrides keyring/dotenv resolution |

## Credits

Inspired by [thorstenkramm/opencode-mistral-vibe](https://github.com/thorstenkramm/opencode-mistral-vibe), an OpenCode plugin with the same key-handling approach.
