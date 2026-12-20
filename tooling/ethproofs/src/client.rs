//! Where the stage bodies go: printed (the default dry run) or posted to an
//! API base URL with a bearer key.

use std::io::{Read, Write};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use serde_json::Value;

/// The time for all attempts of one post, retries and their checks included.
pub const POST_BUDGET: Duration = Duration::from_secs(60);
/// The attempts of a post that others may be waiting behind.
pub const QUICK_ATTEMPTS: u32 = 3;
const ATTEMPT_TIMEOUT: Duration = Duration::from_secs(20);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RETRY_WAIT: Duration = Duration::from_secs(10);
/// Idle connections kept: one for each sink that clones share an agent with.
const IDLE_CONNECTIONS: usize = 4;

fn agent(connect_timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .max_idle_connections_per_host(IDLE_CONNECTIONS)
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
    /// sink's own included, and once it has ended. Then its answer says whether
    /// a failed post may be tried again: false ends the post without a wait.
    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        watch: &mut dyn FnMut(Attempt<'_>) -> bool,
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
/// transport error, a 5xx or a 429. A 409 means already proved. Clones share
/// their connections and the pause that a 429 asks for.
#[derive(Clone)]
pub struct Http {
    agent: ureq::Agent,
    base_url: String,
    api_key: String,
    attempts: u32,
    backoff: Duration,
    /// The most a retry waits, whatever `Retry-After` says.
    longest_wait: Duration,
    /// For one attempt, its reply included.
    attempt_timeout: Duration,
    /// For all attempts of one post, retries and their checks included.
    budget: Duration,
    /// No clone sends before this: the API's limit is for all of them.
    paused_until: Arc<Mutex<Option<Instant>>>,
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
            attempts: QUICK_ATTEMPTS,
            backoff: Duration::from_millis(500),
            longest_wait: MAX_RETRY_WAIT,
            attempt_timeout: ATTEMPT_TIMEOUT,
            budget: POST_BUDGET,
            paused_until: Arc::default(),
        })
    }

    /// Retries until the post's budget is spent, however many attempts that
    /// takes: for a proof, which a short outage must not lose.
    pub fn until_the_budget(mut self) -> Self {
        self.attempts = u32::MAX;
        self
    }

    /// True while a 429 that any clone received asks to wait.
    fn is_paused(&self) -> bool {
        self.paused_until
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|until| until > Instant::now())
    }

    /// Waits out a 429 that any clone received. False when that would take
    /// the post past `deadline`.
    fn wait_for_the_pause(&self, deadline: Instant) -> bool {
        loop {
            let until = *self
                .paused_until
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let now = Instant::now();
            match until {
                Some(until) if until >= deadline => return false,
                Some(until) if until > now => std::thread::sleep(until - now),
                _ => return true,
            }
        }
    }

    /// Holds every clone back for `delay`.
    fn pause(&self, delay: Duration) {
        let until = Instant::now() + delay;
        let mut paused = self
            .paused_until
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *paused = (*paused).max(Some(until));
    }

    /// Every wait of this sink divided by `factor`, for a replay in
    /// fast-forward.
    #[cfg(test)]
    pub(crate) fn sped_up(self, factor: u32) -> Self {
        Self {
            backoff: self.backoff / factor,
            longest_wait: self.longest_wait / factor,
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
        self.post_checked(path, body, &mut || Ok(()), &mut |_| true)
    }

    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        watch: &mut dyn FnMut(Attempt<'_>) -> bool,
    ) -> Result<PostOutcome, String> {
        let url = format!("{}{path}", self.base_url);
        let text = body.to_string();
        let deadline = Instant::now() + self.budget;
        let mut wait = self.backoff;
        let mut last = String::new();
        for attempt in 1..=self.attempts {
            loop {
                if !self.wait_for_the_pause(deadline) {
                    return Err(format!("POST {path}: retry deadline reached (HTTP 429)"));
                }
                before_send()?;
                // The check takes time: another sink may have met a 429
                // meanwhile. After that wait, the check is stale.
                if !self.is_paused() {
                    break;
                }
            }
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
            // Before `watch`, which may write to a slow log: the other sinks
            // must not send meanwhile.
            if let Err(ureq::Error::Status(429, response)) = &response {
                if let Some(after) = response.header("Retry-After").and_then(retry_after) {
                    delay = delay.max(after);
                }
                self.pause(delay.min(self.longest_wait));
            }
            let try_again = match &response {
                Ok(response) | Err(ureq::Error::Status(_, response)) => {
                    watch(Attempt::End(&response.status().to_string()))
                }
                Err(ureq::Error::Transport(_)) => watch(Attempt::End("none")),
            };
            match response {
                Ok(response) if (200..300).contains(&response.status()) => {
                    let reply = response.into_string().unwrap_or_default();
                    return Ok(PostOutcome::Accepted {
                        proof_id: proof_id(&reply),
                    });
                }
                Ok(response) => return Err(format!("POST {path}: HTTP {}", response.status())),
                Err(ureq::Error::Status(409, _)) => return Ok(PostOutcome::AlreadyProved),
                Err(ureq::Error::Status(code, response)) if code < 500 && code != 429 => {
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
            if !try_again {
                return Err(format!(
                    "POST {path}: given up after {attempt} attempts, another proof waits ({last})"
                ));
            }
            if attempt < self.attempts {
                let delay = delay.min(self.longest_wait);
                if delay >= deadline.saturating_duration_since(Instant::now()) {
                    return Err(format!("POST {path}: retry deadline reached ({last})"));
                }
                std::thread::sleep(delay);
                wait = wait.saturating_mul(2).min(self.longest_wait);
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
                &mut |_| {
                    sent = true;
                    true
                },
            )
            .unwrap_err();
        assert!(error.contains("retry deadline reached"), "{error}");
        assert!(!sent, "the hook ran for a request that never went out");
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }

    /// Serves `status` (with `Retry-After: 1` for a 429) until `recovers`,
    /// then 200. Returns the URL and the times of the requests.
    fn outage(status: u16, recovers: Duration) -> (String, Arc<Mutex<Vec<Instant>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&seen);
        let start = Instant::now();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                record.lock().unwrap().push(Instant::now());
                // Up to its body, `null`: closing with unread bytes would
                // reset the connection.
                let mut request = Vec::new();
                while !request.ends_with(b"null") {
                    let mut byte = [0];
                    if stream.read(&mut byte).unwrap_or(0) == 0 {
                        break;
                    }
                    request.push(byte[0]);
                }
                let status = if start.elapsed() < recovers {
                    status
                } else {
                    200
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} X\r\nRetry-After: 1\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                );
            }
        });
        (url, seen)
    }

    /// An outage of 45 s answered with quick 503s (100 times faster here):
    /// three attempts are spent in 1.5 s, a proof's retries outlast it.
    #[test]
    fn a_proof_outlasts_a_short_outage() {
        let post = |persistent: bool| {
            let (url, seen) = outage(503, Duration::from_millis(450));
            let http = Http::new(&url, "key".into()).unwrap().sped_up(100);
            let mut http = if persistent {
                http.until_the_budget()
            } else {
                http
            };
            let outcome = http.post("/proofs/proved", &Value::Null);
            let requests = seen.lock().unwrap().len();
            (outcome, requests)
        };
        assert!(post(false).0.is_err());
        let (outcome, requests) = post(true);
        assert_eq!(outcome, Ok(PostOutcome::Accepted { proof_id: None }));
        // Paced: the waits double up to 10 s.
        assert!(requests <= 12, "{requests} requests");
    }

    /// The retries end with the budget when the outage does not.
    #[test]
    fn a_proof_is_given_up_when_its_budget_is_spent() {
        let (url, _) = outage(503, Duration::from_secs(60));
        let start = Instant::now();
        let error = Http::new(&url, "key".into())
            .unwrap()
            .sped_up(100)
            .until_the_budget()
            .post("/proofs/proved", &Value::Null)
            .unwrap_err();
        assert!(
            error.contains("retry deadline reached (HTTP 503)"),
            "{error}"
        );
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    /// A 429 answered to one sink holds back its clones too, for as long as
    /// the API asks.
    #[test]
    fn a_429_holds_every_clone_back() {
        let (url, seen) = outage(429, Duration::from_millis(50));
        let first = Http::new(&url, "key".into()).unwrap();
        let mut other = first.clone();
        let limited = std::thread::spawn({
            let mut first = first;
            move || first.post("/proofs/proved", &Value::Null)
        });
        std::thread::sleep(Duration::from_millis(300));
        other.post("/proofs/proved", &Value::Null).unwrap();
        limited.join().unwrap().unwrap();
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(seen[1] - seen[0] >= Duration::from_secs(1));
    }

    /// A 429 that another sink receives while this one runs its check holds
    /// the send back, and the check runs again after the wait.
    #[test]
    fn a_429_during_the_check_holds_the_send_back() {
        let (url, seen) = outage(200, Duration::ZERO);
        let mut http = Http::new(&url, "key".into()).unwrap();
        let other = http.clone();
        let start = Instant::now();
        let mut checks = 0;
        http.post_checked(
            "/proofs/proved",
            &Value::Null,
            &mut || {
                checks += 1;
                if checks == 1 {
                    other.pause(Duration::from_millis(300));
                }
                Ok(())
            },
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(checks, 2);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert!(seen[0] - start >= Duration::from_millis(300));
    }

    /// The other sinks are held back before anything is written about a 429.
    #[test]
    fn a_429_pauses_the_others_before_it_is_logged() {
        let (url, _) = outage(429, Duration::from_millis(50));
        let mut http = Http::new(&url, "key".into()).unwrap();
        let other = http.clone();
        let mut paused = Vec::new();
        http.post_checked(
            "/proofs/proved",
            &Value::Null,
            &mut || Ok(()),
            &mut |event| {
                if matches!(event, Attempt::End(_)) {
                    paused.push((event == Attempt::End("429"), other.is_paused()));
                }
                true
            },
        )
        .unwrap();
        assert_eq!(paused, [(true, true), (false, false)]);
    }
}
