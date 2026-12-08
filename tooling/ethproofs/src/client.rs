//! Where the stage bodies go: printed (the default dry run) or posted to an
//! API base URL with a bearer key.

use std::io::Write;
use std::time::{Duration, SystemTime};

use serde_json::Value;

/// What a post came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PostOutcome {
    /// Printed, not sent.
    DryRun,
    /// The server accepted it (the API answers `{"proof_id": n}`).
    Accepted { proof_id: Option<u64> },
    /// 409: the block is already proved for this cluster version.
    AlreadyProved,
}

/// A destination for the stage bodies.
pub trait Sink {
    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String>;
}

/// Prints each body instead of sending it. The `proof` field is replaced by
/// its length and digest in the printed line (the full body is written to a
/// file by the pipeline).
pub struct DryRun<W: Write> {
    out: W,
}

impl<W: Write> DryRun<W> {
    pub fn new(out: W) -> Self {
        Self { out }
    }
}

/// The body as printed: a `proof` string is summarised.
pub fn printable(body: &Value) -> Value {
    let mut body = body.clone();
    if let Some(proof) = body.get_mut("proof")
        && let Some(text) = proof.as_str()
    {
        *proof = Value::String(format!(
            "<base64, {} chars, blake3 {}>",
            text.len(),
            &blake3::hash(text.as_bytes()).to_hex()[..16]
        ));
    }
    body
}

impl<W: Write> Sink for DryRun<W> {
    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        writeln!(self.out, "DRY RUN POST {path} {}", printable(body))
            .map_err(|e| format!("cannot print the dry-run body: {e}"))?;
        Ok(PostOutcome::DryRun)
    }
}

/// Posts to `<base_url><path>` with `Authorization: Bearer <key>`. Retries a
/// transport error, a 5xx or a 429. A 409 means already proved.
pub struct Http {
    agent: ureq::Agent,
    base_url: String,
    api_key: String,
    attempts: u32,
    backoff: Duration,
}

impl std::fmt::Debug for Http {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

/// True when the URL may carry the key: https anywhere, plain http only to
/// this machine (a local mock server). The base URL must have no credentials,
/// query or fragment.
pub fn url_may_carry_key(url: &str) -> bool {
    let has_credentials = std::cell::Cell::new(false);
    let Ok(url) = url::Url::options()
        .syntax_violation_callback(Some(&|violation| {
            if violation == url::SyntaxViolation::EmbeddedCredentials {
                has_credentials.set(true);
            }
        }))
        .parse(url)
    else {
        return false;
    };
    if has_credentials.get() || url.query().is_some() || url.fragment().is_some() {
        return false;
    }
    matches!(
        (url.scheme(), url.host_str()),
        ("https", Some(_)) | ("http", Some("127.0.0.1" | "localhost" | "[::1]"))
    )
}

impl Http {
    /// A client for `base_url` (for example `https://<host>/api/v0`). Refuses
    /// an empty key and a plain-http URL that leaves this machine.
    pub fn new(base_url: &str, api_key: String) -> Result<Self, String> {
        if api_key.trim().is_empty() {
            return Err("the API key is empty".into());
        }
        if !url_may_carry_key(base_url) {
            return Err("use an HTTPS API base URL (HTTP is allowed on localhost) without credentials, a query or a fragment".into());
        }
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(Duration::from_secs(10))
            .timeout(Duration::from_secs(120))
            .build();
        Ok(Self {
            agent,
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            attempts: 3,
            backoff: Duration::from_millis(500),
        })
    }

    /// Sets the number of attempts (at least one) and the first retry's wait
    /// (doubled after each retry).
    pub fn with_retries(mut self, attempts: u32, backoff: Duration) -> Self {
        self.attempts = attempts.max(1);
        self.backoff = backoff;
        self
    }
}

fn proof_id(text: &str) -> Option<u64> {
    serde_json::from_str::<Value>(text)
        .ok()?
        .get("proof_id")?
        .as_u64()
}

fn retry_after(value: &str) -> Option<Duration> {
    let value = value.trim();
    if let Ok(seconds) = value.parse() {
        return Some(Duration::from_secs(seconds));
    }
    let date = httpdate::parse_http_date(value).ok()?;
    Some(date.duration_since(SystemTime::now()).unwrap_or_default())
}

impl Sink for Http {
    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        let url = format!("{}{path}", self.base_url);
        let text = body.to_string();
        let mut wait = self.backoff;
        let mut last = String::new();
        for attempt in 1..=self.attempts {
            let mut delay = wait;
            let response = self
                .agent
                .post(&url)
                .set("Authorization", &format!("Bearer {}", self.api_key))
                .set("Content-Type", "application/json")
                .send_string(&text);
            match response {
                Ok(response) if (200..300).contains(&response.status()) => {
                    let reply = response.into_string().unwrap_or_default();
                    return Ok(PostOutcome::Accepted {
                        proof_id: proof_id(&reply),
                    });
                }
                Ok(response) => return Err(format!("POST {path}: HTTP {}", response.status())),
                Err(ureq::Error::Status(409, _)) => return Ok(PostOutcome::AlreadyProved),
                Err(ureq::Error::Status(429, response)) => {
                    last = "HTTP 429".into();
                    if let Some(after) = response.header("Retry-After").and_then(retry_after) {
                        delay = delay.max(after);
                    }
                }
                Err(ureq::Error::Status(code, response)) if code < 500 => {
                    let reply = response.into_string().unwrap_or_default();
                    return Err(format!("POST {path}: HTTP {code}: {}", reply.trim()));
                }
                Err(ureq::Error::Status(code, _)) => {
                    last = format!("HTTP {code}");
                }
                Err(ureq::Error::Transport(t)) => {
                    last = format!("transport error: {t}");
                }
            }
            if attempt < self.attempts {
                std::thread::sleep(delay);
                wait *= 2;
            }
        }
        Err(format!(
            "POST {path}: failed after {} attempts ({last})",
            self.attempts
        ))
    }
}
