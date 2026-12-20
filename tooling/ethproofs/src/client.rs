//! Where the stage bodies go: printed (the default dry run) or posted to an
//! API base URL with a bearer key.

use std::io::{Read, Write};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

/// The time for all attempts of one post, retries and their checks included.
pub const POST_BUDGET: Duration = Duration::from_secs(60);
const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(20);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RETRY_WAIT: Duration = Duration::from_secs(10);

fn agent(connect_timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(connect_timeout)
        .build()
}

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

/// One request of a post, as it happens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attempt<'a> {
    /// The request goes out now: every check has passed.
    Start,
    /// It ended: an HTTP status, or `none` without an answer.
    End(&'a str),
}

/// A destination for the stage bodies.
pub trait Sink {
    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String>;

    /// Posts like [`Sink::post`], calling `before_send` before every attempt,
    /// retries included. An error from it stops the post, unsent. `watch`
    /// hears of each request right before it goes out, after every check, the
    /// sink's own included, and once it has ended.
    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        watch: &mut dyn FnMut(Attempt<'_>),
    ) -> Result<PostOutcome, String> {
        before_send()?;
        watch(Attempt::Start);
        let outcome = self.post(path, body);
        watch(Attempt::End(match outcome {
            Ok(PostOutcome::AlreadyProved) => "409",
            Ok(_) => "200",
            Err(_) => "none",
        }));
        outcome
    }

    /// True when nothing reaches EthProofs. Only such a sink may take a proof
    /// of a cached witness.
    fn dry_run(&self) -> bool {
        false
    }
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

    fn dry_run(&self) -> bool {
        true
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
    /// For one attempt, its reply included.
    attempt_timeout: Duration,
    /// For all attempts of one post, retries and their checks included.
    budget: Duration,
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
        Ok(Self {
            agent: agent(CONNECT_TIMEOUT),
            base_url: base_url.trim_end_matches('/').to_owned(),
            api_key,
            attempts: 3,
            backoff: Duration::from_millis(500),
            attempt_timeout: ATTEMPT_TIMEOUT,
            budget: POST_BUDGET,
        })
    }

    /// Every wait of this sink divided by `factor`, for a replay in
    /// fast-forward.
    #[cfg(test)]
    pub(crate) fn sped_up(self, factor: u32) -> Self {
        Self {
            backoff: self.backoff / factor,
            attempt_timeout: self.attempt_timeout / factor,
            budget: self.budget / factor,
            ..self
        }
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

/// A refusal's body as a log line: its first 4 KiB read, the API key masked,
/// printable characters only, at most 200 of them.
fn diagnostic(response: ureq::Response, api_key: &str) -> String {
    const MAX_CHARS: usize = 200;
    let mut bytes = Vec::new();
    let _ = response.into_reader().take(4096).read_to_end(&mut bytes);
    let text = String::from_utf8_lossy(&bytes).replace(api_key, "<redacted>");
    let printable: String = text
        .chars()
        .map(|c| if c.is_ascii_graphic() { c } else { ' ' })
        .collect();
    let words = printable.split_whitespace().collect::<Vec<_>>().join(" ");
    match words.char_indices().nth(MAX_CHARS) {
        Some((end, _)) => format!("{}...", &words[..end]),
        None => words,
    }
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
        self.post_checked(path, body, &mut || Ok(()), &mut |_| {})
    }

    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        watch: &mut dyn FnMut(Attempt<'_>),
    ) -> Result<PostOutcome, String> {
        let url = format!("{}{path}", self.base_url);
        let text = body.to_string();
        let deadline = Instant::now() + self.budget;
        let mut wait = self.backoff;
        let mut last = String::new();
        for attempt in 1..=self.attempts {
            before_send()?;
            // Read after the check, which may itself take time.
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!("POST {path}: retry deadline reached ({last})"));
            }
            // ureq's connect timeout takes priority over its request timeout.
            let short_attempt;
            let agent = if remaining < CONNECT_TIMEOUT {
                short_attempt = agent(remaining);
                &short_attempt
            } else {
                &self.agent
            };
            let mut delay = wait;
            watch(Attempt::Start);
            let response = agent
                .post(&url)
                .timeout(remaining.min(self.attempt_timeout))
                .set("Authorization", &format!("Bearer {}", self.api_key))
                .set("Content-Type", "application/json")
                .send_string(&text);
            match &response {
                Ok(response) | Err(ureq::Error::Status(_, response)) => {
                    watch(Attempt::End(&response.status().to_string()));
                }
                Err(ureq::Error::Transport(_)) => watch(Attempt::End("none")),
            }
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
                    let reply = diagnostic(response, &self.api_key);
                    return Err(format!("POST {path}: HTTP {code}: {reply}"));
                }
                Err(ureq::Error::Status(code, _)) => {
                    last = format!("HTTP {code}");
                }
                Err(ureq::Error::Transport(t)) => {
                    last = format!("transport error: {t}");
                }
            }
            if attempt < self.attempts {
                let delay = delay.min(MAX_RETRY_WAIT);
                if delay >= deadline.saturating_duration_since(Instant::now()) {
                    return Err(format!("POST {path}: retry deadline reached ({last})"));
                }
                std::thread::sleep(delay);
                wait = wait.saturating_mul(2);
            }
        }
        Err(format!(
            "POST {path}: failed after {} attempts ({last})",
            self.attempts
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Astra R3-9: a pre-send check that uses up the budget is not followed
    /// by a send.
    #[test]
    fn a_slow_check_that_uses_the_budget_sends_nothing() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let url = format!("http://{}/api/v0", listener.local_addr().unwrap());
        let mut http = Http {
            budget: Duration::from_millis(100),
            ..Http::new(&url, "key".into()).unwrap()
        };
        let mut sent = false;
        let error = http
            .post_checked(
                "/proofs/proved",
                &Value::Null,
                &mut || {
                    std::thread::sleep(Duration::from_millis(200));
                    Ok(())
                },
                &mut |_| sent = true,
            )
            .unwrap_err();
        assert!(error.contains("retry deadline reached"), "{error}");
        assert!(!sent, "the hook ran for a request that never went out");
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}
