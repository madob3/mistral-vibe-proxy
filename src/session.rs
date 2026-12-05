//! Session affinity and per-turn request attribution.

use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderValue};
use lru::LruCache;
use serde_json::Value;
use uuid::Uuid;

pub const AFFINITY_HEADER: &str = "x-affinity";
const SESSION_ID_HEADER: &str = "x-opencode-session-id";
const CALL_TYPE_HEADER: &str = "x-vibe-call-type";
const CACHE_CAPACITY: NonZeroUsize = NonZeroUsize::new(10_000).unwrap();
const HISTORY_IDLE_TTL: Duration = Duration::from_secs(15 * 60);

pub struct Sessions {
    history_key: [u8; blake3::KEY_LEN],
    cache: Mutex<TurnCache>,
}

pub struct Attribution<'a> {
    pub affinity: String,
    pub call_type: &'a str,
    pub message_id: String,
}

impl Sessions {
    pub fn new() -> Result<Self, getrandom::Error> {
        let mut history_key = [0; blake3::KEY_LEN];
        getrandom::fill(&mut history_key)?;
        Ok(Self {
            history_key,
            cache: Mutex::new(TurnCache::new()),
        })
    }

    pub fn attribute<'a>(
        &self,
        explicit_affinity: Option<String>,
        headers: &'a HeaderMap,
        sanitized_chat: &Value,
    ) -> Attribution<'a> {
        let messages = sanitized_chat
            .get("messages")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let digests = history_digests(messages, &self.history_key);
        let (inferred_affinity, timestamp, default_call_type) =
            self.cache.lock().unwrap().by_history_digests(digests);
        let call_type = headers
            .get(CALL_TYPE_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(default_call_type);
        Attribution {
            affinity: explicit_affinity.unwrap_or_else(|| inferred_affinity.to_string()),
            call_type,
            message_id: format!("rs-{timestamp:x}"),
        }
    }

    pub async fn expire_history_periodically(&self) {
        loop {
            tokio::time::sleep(Duration::from_secs(60)).await;
            let mut cache = self.cache.lock().unwrap();
            cache.expire_history(Instant::now());
        }
    }
}

/// Read the explicit key before sanitization removes `prompt_cache_key`.
pub fn session_key<'a>(headers: &'a HeaderMap, chat: &'a Value) -> Option<&'a str> {
    [AFFINITY_HEADER, SESSION_ID_HEADER]
        .into_iter()
        .filter_map(|name| headers.get(name)?.to_str().ok())
        .find(|value| !value.trim().is_empty())
        .or_else(|| {
            let key = chat.get("prompt_cache_key")?.as_str()?;
            (!key.trim().is_empty() && HeaderValue::from_str(key).is_ok()).then_some(key)
        })
}

fn is_user_message(message: &Value) -> bool {
    message.get("role").and_then(Value::as_str) == Some("user")
}

struct HistoryDigests {
    current: blake3::Hash,
    previous: Option<blake3::Hash>,
}

fn history_digests(messages: &[Value], key: &[u8; blake3::KEY_LEN]) -> Option<HistoryDigests> {
    let mut user_positions = messages
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, message)| is_user_message(message).then_some(index));
    let last_user = user_positions.next()?;
    let previous_user = user_positions.next();
    let mut hasher = blake3::Hasher::new_keyed(key);
    let mut previous = None;
    hasher.update(b"[");
    for (index, message) in messages[..=last_user].iter().enumerate() {
        if index != 0 {
            hasher.update(b",");
        }
        serde_json::to_writer(&mut hasher, message)
            .expect("JSON message history can be serialized into a BLAKE3 hasher");
        if Some(index) == previous_user {
            // Finish the shorter JSON array without rehashing its messages.
            previous = Some(hasher.clone().update(b"]").finalize());
        }
    }
    Some(HistoryDigests {
        current: hasher.update(b"]").finalize(),
        previous,
    })
}

struct TurnCache {
    history: LruCache<blake3::Hash, HistoryTurn>,
    last_timestamp: u128,
}

struct HistoryTurn {
    affinity: Uuid,
    timestamp: u128,
    last_used: Instant,
}

impl TurnCache {
    fn new() -> Self {
        Self {
            history: LruCache::new(CACHE_CAPACITY),
            last_timestamp: 0,
        }
    }

    fn by_history_digests(
        &mut self,
        digests: Option<HistoryDigests>,
    ) -> (Uuid, u128, &'static str) {
        let Some(digests) = digests else {
            return (Uuid::new_v4(), self.next_timestamp(), "main_call");
        };
        let now = Instant::now();
        self.expire_history(now);
        if let Some(turn) = self.history.get_mut(&digests.current) {
            turn.last_used = now;
            return (turn.affinity, turn.timestamp, "secondary_call");
        }

        let affinity = digests
            .previous
            .and_then(|previous| self.history.pop(&previous))
            .map_or_else(Uuid::new_v4, |turn| turn.affinity);
        let timestamp = self.next_timestamp();
        self.history.put(
            digests.current,
            HistoryTurn {
                affinity,
                timestamp,
                last_used: now,
            },
        );
        (affinity, timestamp, "main_call")
    }

    fn expire_history(&mut self, now: Instant) {
        while self
            .history
            .peek_lru()
            .is_some_and(|(_, turn)| now.duration_since(turn.last_used) >= HISTORY_IDLE_TTL)
        {
            self.history.pop_lru();
        }
    }

    fn next_timestamp(&mut self) -> u128 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        self.last_timestamp = nanos.max(self.last_timestamp + 1);
        self.last_timestamp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_session_key_falls_back_to_prompt_cache_key() {
        let mut headers = HeaderMap::new();
        let key = "codex-session-42";
        let body = json!({"prompt_cache_key": key});
        assert_eq!(session_key(&headers, &body), Some(key));
        assert_eq!(session_key(&headers, &json!({})), None);
        for invalid in ["", " ", "invalid\nkey"] {
            let body = json!({"prompt_cache_key": invalid});
            assert_eq!(session_key(&headers, &body), None);
        }

        headers.insert(SESSION_ID_HEADER, HeaderValue::from_static("opencode"));
        assert_eq!(session_key(&headers, &body), Some("opencode"));
        headers.insert(AFFINITY_HEADER, HeaderValue::from_static("affinity"));
        assert_eq!(session_key(&headers, &body), Some("affinity"));
    }

    #[test]
    fn explicit_session_key_only_supplies_the_affinity() {
        let sessions = Sessions::new().unwrap();
        let headers = HeaderMap::new();
        let session_key = "explicit-session";
        let mut chat = json!({"messages": [{"role": "user", "content": "first"}]});
        let first = sessions.attribute(Some(session_key.to_owned()), &headers, &chat);
        assert_eq!(first.affinity, session_key);
        assert_eq!(first.call_type, "main_call");

        let repeated = sessions.attribute(None, &headers, &chat);
        assert_ne!(repeated.affinity, session_key);
        assert_eq!(repeated.message_id, first.message_id);
        assert_eq!(repeated.call_type, "secondary_call");

        chat["messages"][0]["content"] = json!("edited");
        let edited = sessions.attribute(Some(session_key.to_owned()), &headers, &chat);
        assert_eq!(edited.affinity, session_key);
        assert_ne!(edited.message_id, first.message_id);
        assert_eq!(edited.call_type, "main_call");
    }

    #[test]
    fn history_cache_moves_the_affinity_to_each_new_turn() {
        let messages = json!([
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
            {"role": "user", "content": "third"}
        ]);
        let messages = messages.as_array().unwrap();
        let key = [1; blake3::KEY_LEN];
        let mut cache = TurnCache::new();
        let first = history_digests(&messages[..1], &key).unwrap();
        let first_digest = first.current;
        let (affinity, first_id, call_type) = cache.by_history_digests(Some(first));
        assert_eq!(call_type, "main_call");

        let second = history_digests(&messages[..3], &key).unwrap();
        let second_digest = second.current;
        let (second_affinity, second_id, call_type) = cache.by_history_digests(Some(second));
        assert_eq!(second_affinity, affinity);
        assert_ne!(second_id, first_id);
        assert_eq!(call_type, "main_call");
        assert!(cache.history.peek(&first_digest).is_none());

        // An exact second-turn match takes precedence over the replayed first turn.
        let first_again = history_digests(&messages[..1], &key);
        let (late_affinity, _, call_type) = cache.by_history_digests(first_again);
        assert_ne!(late_affinity, affinity);
        assert_eq!(call_type, "main_call");
        let second_again = history_digests(&messages[..3], &key);
        assert_eq!(
            cache.by_history_digests(second_again),
            (affinity, second_id, "secondary_call")
        );

        let third = history_digests(messages, &key);
        let (third_affinity, third_id, call_type) = cache.by_history_digests(third);
        assert_eq!(third_affinity, affinity);
        assert_ne!(third_id, second_id);
        assert_eq!(call_type, "main_call");
        assert!(cache.history.peek(&second_digest).is_none());
    }

    #[test]
    fn history_cache_expires_idle_digests_and_skips_requests_without_a_user() {
        let mut cache = TurnCache::new();
        let key = [1; blake3::KEY_LEN];
        let system = json!({"role": "system", "content": "instructions"});
        let no_user = history_digests(std::slice::from_ref(&system), &key);
        assert!(no_user.is_none());
        let (first_affinity, first, _) = cache.by_history_digests(no_user);
        let (second_affinity, second, call_type) = cache.by_history_digests(None);
        assert_ne!(first_affinity, second_affinity);
        assert_ne!(first, second);
        assert_eq!(call_type, "main_call");
        assert!(cache.history.is_empty());

        let user = json!({"role": "user", "content": "continue"});
        let messages = [system, user];
        let digests = history_digests(&messages, &key).unwrap();
        let digest = digests.current;
        let (first_affinity, first, _) = cache.by_history_digests(Some(digests));
        let last_used = cache.history.peek(&digest).unwrap().last_used;
        cache.expire_history(last_used + HISTORY_IDLE_TTL);
        assert!(cache.history.is_empty());
        let (second_affinity, second, call_type) =
            cache.by_history_digests(history_digests(&messages, &key));
        assert_ne!(first_affinity, second_affinity);
        assert_ne!(first, second);
        assert_eq!(call_type, "main_call");
    }
}
