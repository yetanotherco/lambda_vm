use std::io::ErrorKind;
use std::net::TcpStream;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use ethproofs_client::parse::{BlockHash, block_hash};
use ethproofs_client::rpc::{self, quantity, rpc_result};
use serde_json::{Value, json};
use tungstenite::{Error, Message};
use url::Url;

const POLL_INTERVAL: Duration = Duration::from_millis(250);
const WS_RECONNECT_DELAY: Duration = Duration::from_secs(1);
const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WS_IO_TIMEOUT: Duration = Duration::from_secs(30);
const WS_PING: &[u8] = b"newHeads";
/// Mainnet makes a block every 12 s: this long without a new head means the
/// head source has stopped.
const HEAD_SILENCE: Duration = Duration::from_secs(90);
/// After the watchdog put the fallback first, how long it stays first
/// before the primary gets its turn again.
const FALLBACK_FIRST_FOR: Duration = Duration::from_secs(600);

pub struct Head {
    pub number: u64,
    pub timestamp: u64,
    pub hash: BlockHash,
    pub seen: SystemTime,
}

impl Head {
    fn read(value: &Value) -> Option<Self> {
        Some(Self {
            seen: SystemTime::now(),
            number: quantity(&value["number"])?,
            timestamp: quantity(&value["timestamp"])?,
            hash: block_hash(value["hash"].as_str()?)?,
        })
    }
}

/// Admits each new head once: never one below the highest admitted height,
/// and a known hash at that height only once. After `silence` without a new
/// head, the height floor is forgotten, so one wrong, too-high head number
/// cannot stop the follower for good.
struct Heads<F> {
    floor: Option<(u64, BlockHash)>,
    last: Option<(u64, BlockHash)>,
    admitted: Instant,
    silence: Duration,
    modulus: u64,
    enqueue: F,
}

impl<F: FnMut(Head) -> bool> Heads<F> {
    fn new(modulus: u64, silence: Duration, enqueue: F) -> Self {
        Self {
            floor: None,
            last: None,
            admitted: Instant::now(),
            silence,
            modulus,
            enqueue,
        }
    }

    /// False once the follower stopped.
    fn offer(&mut self, head: Head) -> bool {
        let seen = (head.number, head.hash);
        if self.last == Some(seen)
            || self.floor.is_some_and(|(height, hash)| {
                head.number < height || (head.number == height && head.hash == hash)
            })
        {
            return true;
        }
        self.floor = Some(seen);
        self.last = Some(seen);
        self.admitted = Instant::now();
        !head.number.is_multiple_of(self.modulus) || (self.enqueue)(head)
    }

    /// True once per `silence` without a new head; it then forgets the floor.
    fn silent(&mut self) -> bool {
        if self.admitted.elapsed() < self.silence {
            return false;
        }
        self.admitted = Instant::now();
        if let Some((height, _)) = self.floor.take() {
            eprintln!("ETHPROOFS NO NEW HEAD: forgetting the highest head {height}");
        }
        true
    }
}

/// How the WebSocket follower times its reads.
struct WsLimits {
    /// Each read of the TLS and WebSocket handshakes waits at most this long.
    handshake: Duration,
    /// After the handshake, each read waits at most this long, so the
    /// watchdogs run.
    poll: Duration,
    /// Ping after this long without a message; fail if no pong as long.
    ping: Duration,
    /// The subscription must be acknowledged within this.
    ack: Duration,
}

const WS_LIMITS: WsLimits = WsLimits {
    handshake: WS_IO_TIMEOUT,
    poll: Duration::from_secs(1),
    ping: WS_IO_TIMEOUT,
    ack: Duration::from_secs(10),
};

/// The polled head sources: the primary, and with a fallback, the fallback
/// for every call the first fails or does not answer within
/// [`rpc::PRIMARY_CALL_TIMEOUT`]. The watchdog swaps which one goes first.
/// When both fail, the primary is asked once more with the time it has
/// without a fallback.
struct Sources<'a> {
    primary: (&'a str, ureq::Agent),
    fallback: Option<(&'a str, ureq::Agent)>,
    /// The primary's agent without a fallback, for that last try.
    patient: ureq::Agent,
    /// Since when the fallback goes first.
    fallback_first: Option<Instant>,
    /// Whether the second source answered the last call: one log line when
    /// that changes, not one a poll.
    failed_over: bool,
}

impl<'a> Sources<'a> {
    fn new(primary: &'a str, fallback: Option<&'a str>) -> Self {
        let agent = match fallback {
            Some(_) => rpc::primary_agent(),
            None => rpc::agent(),
        };
        Self {
            primary: (primary, agent),
            fallback: fallback.map(|url| (url, rpc::fallback_agent())),
            patient: rpc::agent(),
            fallback_first: None,
            failed_over: false,
        }
    }

    /// `call`'s answer from the first source, else from the second.
    fn call<T>(&mut self, what: &str, call: impl Fn(&ureq::Agent, &str) -> Option<T>) -> Option<T> {
        let Some(fallback) = &self.fallback else {
            return call(&self.primary.1, self.primary.0);
        };
        if self
            .fallback_first
            .is_some_and(|since| since.elapsed() >= FALLBACK_FIRST_FOR)
        {
            self.fallback_first = None;
            eprintln!("ETHPROOFS HEADS SWITCH: the primary goes first again");
        }
        let ((first, first_name), (second, second_name)) = if self.fallback_first.is_some() {
            ((fallback, "fallback"), (&self.primary, "primary"))
        } else {
            ((&self.primary, "primary"), (fallback, "fallback"))
        };
        if let Some(value) = call(&first.1, first.0) {
            if std::mem::take(&mut self.failed_over) {
                eprintln!("ETHPROOFS HEADS: the {first_name} answers again");
            }
            return Some(value);
        }
        let value = call(&second.1, second.0);
        if value.is_some() && !self.failed_over {
            self.failed_over = true;
            eprintln!(
                "ETHPROOFS HEADS FAILOVER {what}: the {first_name} failed, the {second_name} answered"
            );
        }
        value.or_else(|| call(&self.patient, self.primary.0))
    }

    /// The watchdog found no new head: with a fallback, the other source
    /// goes first.
    fn switch(&mut self) {
        if self.fallback.is_none() {
            return;
        }
        self.failed_over = false;
        self.fallback_first = match self.fallback_first {
            None => Some(Instant::now()),
            Some(_) => None,
        };
        eprintln!(
            "ETHPROOFS HEADS SWITCH: the {} goes first",
            if self.fallback_first.is_some() {
                "fallback"
            } else {
                "primary"
            }
        );
    }
}

pub fn follow(
    http_url: &str,
    fallback: Option<&str>,
    ws_url: Option<&str>,
    modulus: u64,
    enqueue: impl FnMut(Head) -> bool,
) -> Result<(), String> {
    let mut heads = Heads::new(modulus, HEAD_SILENCE, enqueue);

    if let Some(url) = ws_url {
        eprintln!("Following newHeads over WebSocket (modulus {modulus})");
        loop {
            match subscribe(url, &mut heads, &WS_LIMITS) {
                Ok(()) => return Err("fetcher stopped".into()),
                Err(error) => eprintln!("{error}; reconnecting in 1 second"),
            }
            thread::sleep(WS_RECONNECT_DELAY);
        }
    }

    eprintln!("Polling the block number over HTTP (modulus {modulus})");
    let mut sources = Sources::new(http_url, fallback);
    let mut last_header = None;
    let mut last_height = None;
    loop {
        let start = Instant::now();
        let height = sources.call("eth_blockNumber", |agent, url| {
            rpc_result(agent, url, "eth_blockNumber", json!([])).and_then(|value| quantity(&value))
        });
        last_height = height.or(last_height);
        match height {
            // While a selected height is the tip, its header is read again on
            // every poll, so a block replaced at that height is admitted
            // (`Heads::offer` admits a new hash at the same height).
            Some(height) if last_header != Some(height) || height.is_multiple_of(modulus) => {
                let head = sources.call("eth_getBlockByNumber", |agent, url| {
                    rpc::header(agent, url, height).and_then(|value| Head::read(&value))
                });
                if let Some(head) = head {
                    last_header = Some(height);
                    if !heads.offer(head) {
                        return Err("fetcher stopped".into());
                    }
                } else {
                    eprintln!("eth_getBlockByNumber request failed for block {height}");
                }
            }
            Some(_) => {}
            None => eprintln!("eth_blockNumber request failed"),
        }
        if heads.silent() {
            eprintln!(
                "ETHPROOFS NO NEW HEAD for {} s: the RPC node reports height {}",
                HEAD_SILENCE.as_secs(),
                last_height.map_or("n/a".into(), |height| height.to_string())
            );
            // The next poll reads the tip's header again.
            last_header = None;
            sources.switch();
        }
        thread::sleep(POLL_INTERVAL.saturating_sub(start.elapsed()));
    }
}

/// Follows newHeads until the follower stops (`Ok`) or the subscription
/// fails, goes unacknowledged or delivers no new head for the silence
/// (`Err`, and the caller reconnects).
fn subscribe<F: FnMut(Head) -> bool>(
    url: &str,
    heads: &mut Heads<F>,
    limits: &WsLimits,
) -> Result<(), String> {
    let url = Url::parse(url).map_err(|_| "invalid WebSocket URL")?;
    let addresses = url
        .socket_addrs(|| None)
        .map_err(|_| "WebSocket DNS lookup failed")?;
    let deadline = Instant::now() + WS_CONNECT_TIMEOUT;
    let stream = addresses
        .into_iter()
        .find_map(|address| {
            let remaining = deadline.checked_duration_since(Instant::now())?;
            TcpStream::connect_timeout(&address, remaining).ok()
        })
        .ok_or("WebSocket connection failed")?;
    // The timeouts belong to the socket: a clone sets them after the
    // handshake has taken the stream.
    let watchdog = stream
        .try_clone()
        .map_err(|_| "cannot set WebSocket read timeout")?;
    stream
        .set_read_timeout(Some(limits.handshake))
        .map_err(|_| "cannot set WebSocket read timeout")?;
    stream
        .set_write_timeout(Some(WS_IO_TIMEOUT))
        .map_err(|_| "cannot set WebSocket write timeout")?;
    let (mut socket, _) =
        tungstenite::client_tls(url.as_str(), stream).map_err(|_| "WebSocket handshake failed")?;
    watchdog
        .set_read_timeout(Some(limits.poll))
        .map_err(|_| "cannot set WebSocket read timeout")?;
    let request =
        json!({"jsonrpc": "2.0", "id": 1, "method": "eth_subscribe", "params": ["newHeads"]});
    socket
        .send(Message::text(request.to_string()))
        .map_err(|_| "WebSocket subscription request failed")?;

    let opened = Instant::now();
    let mut subscription = None;
    let mut last_read = Instant::now();
    let mut ping_sent: Option<Instant> = None;
    loop {
        if subscription.is_none() && opened.elapsed() >= limits.ack {
            return Err(format!(
                "newHeads subscription not acknowledged within {} s",
                limits.ack.as_secs_f64()
            ));
        }
        if heads.silent() {
            return Err(format!(
                "ETHPROOFS NO NEW HEAD over WebSocket for {} s",
                heads.silence.as_secs_f64()
            ));
        }
        let message = match socket.read() {
            Ok(message) => message,
            Err(Error::Io(error))
                if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
            {
                match ping_sent {
                    Some(sent) if sent.elapsed() >= limits.ping => {
                        return Err("WebSocket pong timed out".into());
                    }
                    None if last_read.elapsed() >= limits.ping => {
                        socket
                            .send(Message::Ping(WS_PING.into()))
                            .map_err(|_| "WebSocket ping failed")?;
                        ping_sent = Some(Instant::now());
                    }
                    _ => {}
                }
                continue;
            }
            Err(_) => return Err("WebSocket read failed".into()),
        };
        last_read = Instant::now();
        match message {
            Message::Text(text) => {
                let Ok(message) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                if message["id"] == 1 {
                    subscription = Some(
                        message["result"]
                            .as_str()
                            .ok_or("newHeads subscription refused")?
                            .to_owned(),
                    );
                }
                let params = &message["params"];
                if message["method"] == "eth_subscription"
                    && subscription
                        .as_deref()
                        .is_some_and(|id| params["subscription"] == id)
                    && let Some(head) = Head::read(&params["result"])
                    && !heads.offer(head)
                {
                    return Ok(());
                }
            }
            Message::Ping(_) => socket.flush().map_err(|_| "WebSocket pong failed")?,
            Message::Pong(payload) if payload.as_ref() == WS_PING => ping_sent = None,
            Message::Close(_) => return Err("WebSocket closed".into()),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use tiny_http::{Response, Server};

    /// Answers JSON-RPC calls with `answer(method, call)` until no call
    /// arrives for two seconds.
    fn rpc_mock(answer: impl Fn(&str, usize) -> Value + Send + 'static) -> String {
        let server = Server::http("127.0.0.1:0").unwrap();
        let url = format!("http://{}", server.server_addr());
        thread::spawn(move || {
            let mut calls = std::collections::HashMap::<String, usize>::new();
            while let Ok(Some(mut request)) = server.recv_timeout(Duration::from_secs(2)) {
                let body: Value = serde_json::from_reader(request.as_reader()).unwrap();
                let method = body["method"].as_str().unwrap().to_owned();
                let call = calls.entry(method.clone()).or_default();
                let reply = json!({"jsonrpc": "2.0", "id": 1, "result": answer(&method, *call)});
                *call += 1;
                let _ = request.respond(Response::from_string(reply.to_string()));
            }
        });
        url
    }

    fn header(number: u64, hash: u8) -> Value {
        json!({
            "number": format!("0x{number:x}"),
            "timestamp": "0x1",
            "hash": format!("0x{}", format!("{hash:02x}").repeat(32)),
        })
    }

    /// Runs `follow` until `wanted` heads are enqueued, or panics after 5 s.
    fn followed(url: String, ws: Option<String>, modulus: u64, wanted: usize) -> Vec<(u64, u8)> {
        let (sent, heads) = mpsc::channel();
        thread::spawn(move || {
            let mut seen = 0;
            let _ = follow(&url, None, ws.as_deref(), modulus, |head| {
                seen += 1;
                let _ = sent.send((head.number, head.hash[0]));
                seen < wanted
            });
        });
        (0..wanted)
            .map(|_| heads.recv_timeout(Duration::from_secs(5)).expect("no head"))
            .collect()
    }

    /// Invariant 4: a block replaced at the selected height while it is the
    /// tip is admitted, though the height never changes.
    #[test]
    fn polling_admits_a_block_replaced_at_the_same_height() {
        let url = rpc_mock(|method, call| match method {
            "eth_blockNumber" => json!("0x64"),
            _ => header(100, if call < 3 { 0xaa } else { 0xbb }),
        });
        assert_eq!(followed(url, None, 100, 2), [(100, 0xaa), (100, 0xbb)]);
    }

    /// Polls with a fallback until `wanted` heads are enqueued, or panics
    /// after 5 s.
    fn followed_with(url: String, fallback: String, wanted: usize) -> Vec<(u64, u8)> {
        let (sent, heads) = mpsc::channel();
        thread::spawn(move || {
            let mut seen = 0;
            let _ = follow(&url, Some(&fallback), None, 1, |head| {
                seen += 1;
                let _ = sent.send((head.number, head.hash[0]));
                seen < wanted
            });
        });
        (0..wanted)
            .map(|_| heads.recv_timeout(Duration::from_secs(5)).expect("no head"))
            .collect()
    }

    /// A mock whose calls are counted.
    fn counted(height: u64, hash: u8) -> (String, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let url = rpc_mock(move |method, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            match method {
                "eth_blockNumber" => json!(format!("0x{height:x}")),
                _ => header(height, hash),
            }
        });
        (url, calls)
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A healthy primary gives every head; the fallback is never asked.
    #[test]
    fn a_healthy_primary_keeps_the_fallback_idle() {
        let (primary, _) = counted(100, 0xaa);
        let (fallback, fallback_calls) = counted(101, 0xbb);
        assert_eq!(followed_with(primary, fallback, 1), [(100, 0xaa)]);
        thread::sleep(Duration::from_millis(600));
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 0);
    }

    /// A primary that refuses connections, or answers without a result,
    /// leaves the heads to the fallback.
    #[test]
    fn a_failing_primary_hands_heads_to_the_fallback() {
        let refused = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", listener.local_addr().unwrap())
        };
        let lagging = rpc_mock(|method, _| match method {
            "eth_blockNumber" => json!("0x64"),
            _ => Value::Null,
        });
        for primary in [refused, lagging] {
            let (fallback, _) = counted(100, 0xbb);
            assert_eq!(followed_with(primary, fallback, 1), [(100, 0xbb)]);
        }
    }

    /// With the fallback down, a primary slower than its per-call timeout
    /// still gives heads.
    #[test]
    fn a_slow_primary_gives_heads_when_the_fallback_is_down() {
        let primary = rpc_mock(|method, _| match method {
            "eth_blockNumber" => {
                thread::sleep(Duration::from_millis(1200));
                json!("0x64")
            }
            _ => header(100, 0xaa),
        });
        let refused = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", listener.local_addr().unwrap())
        };
        assert_eq!(followed_with(primary, refused, 1), [(100, 0xaa)]);
    }

    /// The watchdog's switch puts the fallback first, then the primary
    /// again on the next switch.
    #[test]
    fn the_watchdog_switch_puts_the_other_source_first() {
        let (primary, primary_calls) = counted(100, 0xaa);
        let (fallback, fallback_calls) = counted(100, 0xbb);
        let mut sources = Sources::new(&primary, Some(&fallback));
        let number = |sources: &mut Sources| {
            sources.call("eth_blockNumber", |agent, url| {
                rpc_result(agent, url, "eth_blockNumber", json!([]))
            })
        };
        assert!(number(&mut sources).is_some());
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        sources.switch();
        assert!(number(&mut sources).is_some());
        assert_eq!(fallback_calls.load(Ordering::SeqCst), 1);
        assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
        sources.switch();
        assert!(number(&mut sources).is_some());
        assert_eq!(primary_calls.load(Ordering::SeqCst), 2);
        // Without a fallback, the switch changes nothing.
        let mut alone = Sources::new(&primary, None);
        alone.switch();
        assert!(number(&mut alone).is_some());
        assert_eq!(primary_calls.load(Ordering::SeqCst), 3);
    }

    fn head(number: u64, hash: u8) -> Head {
        Head::read(&header(number, hash)).unwrap()
    }

    /// Fable F1: a too-high head number stops admitting heads only until the
    /// watchdog fires; a head already admitted is not admitted twice.
    #[test]
    fn the_watchdog_forgets_a_too_high_head() {
        let mut admitted = Vec::new();
        {
            let mut heads = Heads::new(1, Duration::from_millis(100), |head: Head| {
                admitted.push(head.number);
                true
            });
            assert!(heads.offer(head(1_000_000, 1)));
            assert!(heads.offer(head(100, 2)));
            assert!(!heads.silent());
            thread::sleep(Duration::from_millis(150));
            assert!(heads.silent());
            assert!(heads.offer(head(1_000_000, 1)));
            assert!(heads.offer(head(101, 3)));
            assert!(heads.offer(head(101, 4)));
            assert!(heads.offer(head(100, 5)));
        }
        assert_eq!(admitted, [1_000_000, 101, 101]);
    }

    /// A WebSocket server that acknowledges the subscription (or not), then
    /// answers nothing but pings.
    fn silent_ws(ack: bool) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut socket = tungstenite::accept(stream).unwrap();
            let _request = socket.read().unwrap();
            if ack {
                let reply = json!({"jsonrpc": "2.0", "id": 1, "result": "0xfeed"});
                socket.send(Message::text(reply.to_string())).unwrap();
            }
            while socket.read().is_ok() {}
        });
        url
    }

    const TEST_LIMITS: WsLimits = WsLimits {
        handshake: Duration::from_secs(5),
        poll: Duration::from_millis(50),
        ping: Duration::from_millis(100),
        ack: Duration::from_millis(500),
    };

    /// Astra 3: a subscription that is never acknowledged reconnects.
    #[test]
    fn an_unacknowledged_subscription_reconnects() {
        let mut heads = Heads::new(1, Duration::from_secs(60), |_| true);
        let start = Instant::now();
        let error = subscribe(&silent_ws(false), &mut heads, &TEST_LIMITS).unwrap_err();
        assert!(error.contains("not acknowledged"), "{error}");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{:?}",
            start.elapsed()
        );
    }

    /// Astra 3 and Fable F1: a socket that answers pings but delivers no head
    /// reconnects after the silence.
    #[test]
    fn a_socket_without_new_heads_reconnects() {
        let mut heads = Heads::new(1, Duration::from_secs(1), |_| true);
        let start = Instant::now();
        let error = subscribe(&silent_ws(true), &mut heads, &TEST_LIMITS).unwrap_err();
        assert!(error.contains("NO NEW HEAD"), "{error}");
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "{:?}",
            start.elapsed()
        );
    }

    /// Fable R3 M-new: a handshake slower than the watchdog's poll still
    /// connects, and heads then arrive.
    #[test]
    fn a_handshake_slower_than_the_poll_connects() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            thread::sleep(Duration::from_millis(300));
            let mut socket = tungstenite::accept(stream).unwrap();
            let _request = socket.read().unwrap();
            let ack = json!({"jsonrpc": "2.0", "id": 1, "result": "0xfeed"});
            socket.send(Message::text(ack.to_string())).unwrap();
            let head = json!({
                "jsonrpc": "2.0",
                "method": "eth_subscription",
                "params": {"subscription": "0xfeed", "result": header(100, 0xaa)},
            });
            socket.send(Message::text(head.to_string())).unwrap();
            while socket.read().is_ok() {}
        });
        let mut admitted = Vec::new();
        {
            let mut heads = Heads::new(1, Duration::from_secs(60), |head: Head| {
                admitted.push(head.number);
                false
            });
            subscribe(&url, &mut heads, &TEST_LIMITS).unwrap();
        }
        assert_eq!(admitted, [100]);
    }
}
