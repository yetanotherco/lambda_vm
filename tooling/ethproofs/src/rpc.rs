use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::parse::{BlockHash, block_hash};

pub fn agent() -> ureq::Agent {
    agent_within(RPC_TIMEOUT)
}

/// An agent whose every request, connect included, ends within `limit`.
/// ureq's connect timeout (30 s by default) otherwise outranks the request's.
fn agent_within(limit: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(limit)
        .timeout(limit)
        .build()
}

pub fn header(agent: &ureq::Agent, url: &str, number: u64) -> Option<Value> {
    let header = rpc_result(
        agent,
        url,
        "eth_getBlockByNumber",
        json!([format!("0x{number:x}"), false]),
    )?;
    (quantity(&header["number"])? == number).then_some(header)
}

/// A canonical-hash lookup's time when its caller has no deadline of its
/// own.
pub const LOOKUP_BUDGET: Duration = Duration::from_secs(15);
const CANONICAL_RETRY: Duration = Duration::from_millis(500);
const RPC_TIMEOUT: Duration = Duration::from_secs(5);

/// The canonical hash at `number`, retried until `deadline`: one failed call
/// never decides, only a hash the node returns does. Every attempt, connect
/// included, ends by the deadline; `None` when none got an answer.
pub fn canonical_hash(url: &str, number: u64, deadline: Instant) -> Option<BlockHash> {
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        let agent = agent_within(remaining.min(RPC_TIMEOUT));
        let hash =
            header(&agent, url, number).and_then(|header| block_hash(header["hash"].as_str()?));
        if hash.is_some() || Instant::now() + CANONICAL_RETRY >= deadline {
            return hash;
        }
        eprintln!("Block {number}: canonical hash lookup failed, retrying");
        thread::sleep(CANONICAL_RETRY);
    }
}

pub fn rpc_result(agent: &ureq::Agent, url: &str, method: &str, params: Value) -> Option<Value> {
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
    let response = agent
        .post(url)
        .set("Content-Type", "application/json")
        .send_string(&request.to_string())
        .ok()?;
    if !(200..300).contains(&response.status()) {
        return None;
    }
    let mut reply: Value = serde_json::from_reader(response.into_reader()).ok()?;
    reply.as_object_mut()?.remove("result")
}

pub fn quantity(value: &Value) -> Option<u64> {
    u64::from_str_radix(value.as_str()?.strip_prefix("0x")?, 16).ok()
}

/// Connections one relay serves at once, within the process-wide [`WORKERS`]
/// ceiling. Another is answered 503 at once, never given a thread. A worker
/// whose pooled write blocks past the deadline (ureq clears that socket's
/// write timeout) holds its thread and one bounded request until the write
/// ends; against a dead peer that is when TCP gives up retransmitting, and
/// both bounds cap how many such threads there can be.
const RELAY_WORKERS: usize = 8;
const RELAY_POLL: Duration = Duration::from_millis(20);
const RELAY_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// The largest request body the relay forwards. Replay's JSON-RPC calls
/// (`debug_executionWitness`, `eth_*`) are a few hundred bytes. ureq writes a
/// request on a reused (pooled) connection with no write timer, so the bound
/// keeps that write one small write into an empty send buffer: a pooled
/// connection's buffer was drained when its previous reply was read, and a
/// stock send buffer holds about five times this.
const MAX_RPC_REQUEST_BYTES: u64 = 16 << 10;
const MAX_RPC_HEAD_BYTES: usize = 64 << 10;

/// Serve replay's JSON-RPC requests on loopback while `replay` runs. Each
/// forwarded request may run until the calling stage's `deadline`, so the
/// relay never cuts a request the stage still waits for. Returning never
/// waits for a request in flight, and every thread of the relay ends by the
/// deadline: each local read and write and the upstream request are bounded
/// by it.
pub(crate) fn with_relay<T>(
    upstream: &str,
    deadline: Instant,
    replay: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, String> {
    let relay = Relay::start(upstream, deadline)?;
    replay(&relay.url)
}

/// A loopback HTTP relay: one request a connection, answered with
/// `Connection: close`.
struct Relay {
    url: String,
    stop: Arc<AtomicBool>,
    /// The accepting thread and the connections it serves.
    #[cfg(test)]
    live: Arc<AtomicUsize>,
}

/// Counts a relay thread for as long as it lives.
struct Live(Arc<AtomicUsize>);

impl Live {
    fn new(count: &Arc<AtomicUsize>) -> Self {
        count.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(count))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Relay workers alive in this process, across every relay: workers stranded
/// in a blocked write (one relay's bound does not survive it) can never pile
/// up past `limit` over many blocks.
struct Workers {
    live: AtomicUsize,
    limit: usize,
    /// When the last alert was printed, and how many were.
    alerted: Mutex<Option<Instant>>,
    alerts: AtomicUsize,
}

/// The process-wide ceiling: well above one relay's 8, so a few stuck threads
/// do not refuse every later block, and loud when reached.
static WORKERS: Workers = Workers::new(32);
const STUCK_ALERT_EVERY: Duration = Duration::from_secs(60);

impl Workers {
    const fn new(limit: usize) -> Self {
        Self {
            live: AtomicUsize::new(0),
            limit,
            alerted: Mutex::new(None),
            alerts: AtomicUsize::new(0),
        }
    }

    /// A slot held until the returned guard drops; `None` at the limit.
    fn take(&'static self) -> Option<Slot> {
        self.live
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |live| {
                (live < self.limit).then_some(live + 1)
            })
            .ok()
            .map(|_| Slot(self))
    }

    /// One alert line a minute at most.
    fn alert(&self) {
        let mut alerted = self.alerted.lock().unwrap_or_else(PoisonError::into_inner);
        if alerted.is_none_or(|at| at.elapsed() >= STUCK_ALERT_EVERY) {
            *alerted = Some(Instant::now());
            self.alerts.fetch_add(1, Ordering::SeqCst);
            eprintln!(
                "ETHPROOFS ALERT relay workers stuck: {}",
                self.live.load(Ordering::SeqCst)
            );
        }
    }
}

struct Slot(&'static Workers);

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.live.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Relay {
    fn start(upstream: &str, deadline: Instant) -> Result<Self, String> {
        Self::start_in(upstream, deadline, &WORKERS)
    }

    fn start_in(
        upstream: &str,
        deadline: Instant,
        workers: &'static Workers,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .and_then(|listener| listener.set_nonblocking(true).map(|()| listener))
            .map_err(|e| format!("cannot start the RPC relay: {e}"))?;
        let url = format!(
            "http://{}",
            listener
                .local_addr()
                .map_err(|e| format!("cannot start the RPC relay: {e}"))?
        );
        // One agent for the relay: its pooled connections spare each request
        // a DNS lookup, a TCP connect and a TLS handshake.
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(RELAY_CONNECT_TIMEOUT)
            .build();
        let stop = Arc::new(AtomicBool::new(false));
        let live = Arc::new(AtomicUsize::new(0));
        let accepting = Live::new(&live);
        let (stopped, upstream) = (Arc::clone(&stop), upstream.to_owned());
        thread::Builder::new()
            .name("rpc-relay".into())
            .spawn(move || {
                let count = Arc::clone(&accepting.0);
                while !stopped.load(Ordering::Relaxed) && Instant::now() < deadline {
                    let Ok((stream, _)) = listener.accept() else {
                        thread::sleep(RELAY_POLL);
                        continue;
                    };
                    // The count includes this thread.
                    let slot = if count.load(Ordering::SeqCst) > RELAY_WORKERS {
                        None
                    } else {
                        let slot = workers.take();
                        if slot.is_none() {
                            workers.alert();
                        }
                        slot
                    };
                    let Some(slot) = slot else {
                        // A short write into a fresh socket's empty buffer;
                        // non-blocking, so it never holds this thread.
                        let mut stream = stream;
                        let _ = stream.set_nonblocking(true).and_then(|()| {
                            stream.write_all(
                                b"HTTP/1.1 503 Relay\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            )
                        });
                        continue;
                    };
                    let serving = (Live::new(&count), slot);
                    let (agent, upstream) = (agent.clone(), upstream.clone());
                    let _ = thread::Builder::new()
                        .name("rpc-relay".into())
                        .spawn(move || {
                            let _serving = serving;
                            let _ = serve(stream, &agent, &upstream, deadline);
                        });
                }
                drop(accepting);
            })
            .map_err(|e| format!("cannot start the RPC relay: {e}"))?;
        Ok(Self {
            url,
            stop,
            #[cfg(test)]
            live,
        })
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A local connection whose every read and write ends by the deadline.
struct Local {
    stream: TcpStream,
    deadline: Instant,
}

impl Local {
    fn remaining(&self) -> io::Result<Duration> {
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::Error::new(io::ErrorKind::TimedOut, "relay deadline"))
        } else {
            Ok(remaining)
        }
    }

    /// A body-less answer.
    fn status(&mut self, code: u16) -> io::Result<()> {
        write!(
            self,
            "HTTP/1.1 {code} Relay\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
    }
}

impl Read for Local {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.stream.set_read_timeout(Some(self.remaining()?))?;
        self.stream.read(buf)
    }
}

impl Write for Local {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.stream.set_write_timeout(Some(self.remaining()?))?;
        self.stream.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

/// The body length a request head asks to send, for `POST /` only, or the
/// status that refuses it.
fn body_length(head: &str) -> Result<u64, u16> {
    let mut lines = head.split("\r\n");
    let mut request = lines.next().unwrap_or_default().split(' ');
    if request.next() != Some("POST") || request.next() != Some("/") {
        return Err(404);
    }
    let mut length = None;
    for (name, value) in lines.filter_map(|line| line.split_once(':')) {
        if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err(501);
        }
        if name.eq_ignore_ascii_case("content-length") {
            length = Some(value.trim().parse::<u64>().map_err(|_| 400u16)?);
        }
    }
    match length {
        None => Err(411),
        Some(length) if length > MAX_RPC_REQUEST_BYTES => Err(413),
        Some(length) => Ok(length),
    }
}

fn serve(
    stream: TcpStream,
    agent: &ureq::Agent,
    upstream: &str,
    deadline: Instant,
) -> io::Result<()> {
    stream.set_nonblocking(false)?;
    let mut local = Local { stream, deadline };
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
            break end;
        }
        if bytes.len() > MAX_RPC_HEAD_BYTES {
            return local.status(431);
        }
        match local.read(&mut chunk)? {
            0 => return Ok(()),
            read => bytes.extend_from_slice(&chunk[..read]),
        }
    };
    let length = match body_length(&String::from_utf8_lossy(&bytes[..head_end])) {
        Ok(length) => length,
        Err(code) => return local.status(code),
    };
    let mut body = bytes.split_off(head_end + 4);
    if body.len() as u64 > length {
        return local.status(400);
    }
    // Content-Length is at most MAX_RPC_REQUEST_BYTES, so this fits.
    let missing = length - body.len() as u64;
    (&mut local).take(missing).read_to_end(&mut body)?;
    if (body.len() as u64) < length {
        return Ok(());
    }

    let remaining = local.remaining()?;
    // ureq's connect timeout outranks the request's: near the deadline, a
    // one-off agent caps the connect at what is left. The request timeout
    // bounds the reply, its body included.
    let short;
    let agent = if remaining < RELAY_CONNECT_TIMEOUT {
        short = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(remaining)
            .build();
        &short
    } else {
        agent
    };
    let response = agent
        .post(upstream)
        .timeout(remaining)
        .set("Content-Type", "application/json")
        .send_bytes(&body);
    match response {
        Ok(reply) if (200..300).contains(&reply.status()) => {
            let length = reply
                .header("Content-Length")
                .and_then(|length| length.trim().parse::<u64>().ok())
                .map_or_else(String::new, |length| {
                    format!("Content-Length: {length}\r\n")
                });
            write!(
                local,
                "HTTP/1.1 {} Relay\r\nContent-Type: application/json\r\n{length}Connection: close\r\n\r\n",
                reply.status()
            )?;
            io::copy(&mut reply.into_reader(), &mut local)?;
            local.flush()
        }
        Ok(_) | Err(ureq::Error::Transport(_)) => local.status(502),
        Err(ureq::Error::Status(status, _)) => local.status(status),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiny_http::{Response, Server};

    #[test]
    fn relay_forwards_the_body_to_the_configured_upstream_url() {
        let upstream = Server::http((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/provider?key=test", upstream.server_addr());
        let worker = thread::spawn(move || {
            let mut request = upstream
                .recv_timeout(Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(request.url(), "/provider?key=test");
            let body: Value = serde_json::from_reader(request.as_reader()).unwrap();
            assert_eq!(body["method"], "debug_executionWitness");
            request
                .respond(Response::from_string(r#"{"result":{"witness":true}}"#))
                .unwrap();
        });

        with_relay(
            &url,
            Instant::now() + Duration::from_secs(30),
            |local_url| {
                assert_ne!(local_url, url);
                assert_eq!(
                    rpc_result(
                        &agent(),
                        local_url,
                        "debug_executionWitness",
                        json!(["0x1"])
                    ),
                    Some(json!({"witness": true}))
                );
                Ok(())
            },
        )
        .unwrap();
        worker.join().unwrap();
    }

    /// Astra R4-M1: a lookup against a node that never answers ends by its
    /// deadline, connect and request included.
    #[test]
    fn a_canonical_lookup_ends_by_its_deadline() {
        // TEST-NET-1 (RFC 5737): a connect there is never answered, so only
        // the connect cap ends it (ureq's own default is 30 s).
        let url = "http://192.0.2.1:9/";
        let start = Instant::now();
        assert_eq!(
            canonical_hash(url, 7, start + Duration::from_millis(800)),
            None
        );
        assert!(
            start.elapsed() < Duration::from_millis(1500),
            "{:?}",
            start.elapsed()
        );
    }

    /// The test's end of a connection, or a panic after `limit`: a fixture
    /// never hangs the test.
    fn accept_within(listener: &TcpListener, limit: Duration) -> TcpStream {
        listener.set_nonblocking(true).unwrap();
        let deadline = Instant::now() + limit;
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    return stream;
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "no connection within {limit:?}");
                    thread::sleep(Duration::from_millis(10));
                }
                Err(error) => panic!("accept failed: {error}"),
            }
        }
    }

    /// Invariant 3: teardown never waits for a hung upstream once replay
    /// has returned.
    #[test]
    fn relay_teardown_does_not_wait_for_a_hung_upstream() {
        let upstream = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/", upstream.local_addr().unwrap());
        let (accepted, connected) = std::sync::mpsc::channel();
        let holder = thread::spawn(move || {
            let connection = accept_within(&upstream, Duration::from_secs(5));
            accepted.send(()).unwrap();
            // Hold the connection, unanswered, until the test ends.
            thread::sleep(Duration::from_secs(3));
            drop(connection);
        });
        let start = Instant::now();
        with_relay(
            &url,
            Instant::now() + Duration::from_secs(60),
            |local_url| {
                let local_url = local_url.to_owned();
                thread::spawn(move || rpc_result(&agent(), &local_url, "eth_chainId", json!([])));
                connected.recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(())
            },
        )
        .unwrap();
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{:?}",
            start.elapsed()
        );
        holder.join().unwrap();
    }

    /// Invariant 3: a forwarded request runs until the stage deadline, and no
    /// longer.
    #[test]
    fn relay_requests_run_until_the_stage_deadline() {
        let upstream = Server::http((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/", upstream.server_addr());
        let slow = thread::spawn(move || {
            for _ in 0..2 {
                let request = upstream.recv().unwrap();
                thread::sleep(Duration::from_millis(1500));
                let _ = request.respond(Response::from_string(r#"{"result":"0x1"}"#));
            }
        });
        let call = |deadline: Duration| {
            with_relay(&url, Instant::now() + deadline, |local_url| {
                Ok(rpc_result(&agent(), local_url, "eth_chainId", json!([])))
            })
            .unwrap()
        };
        assert_eq!(call(Duration::from_secs(4)), Some(json!("0x1")));
        let start = Instant::now();
        assert_eq!(call(Duration::from_millis(300)), None);
        assert!(
            start.elapsed() < Duration::from_millis(1200),
            "{:?}",
            start.elapsed()
        );
        slow.join().unwrap();
    }

    /// Astra R3-5: a local client that stalls in the middle of its request,
    /// or never reads its reply, holds no relay thread past the deadline.
    #[test]
    fn relay_threads_end_by_the_deadline() {
        let upstream = Server::http((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/", upstream.server_addr());
        thread::spawn(move || {
            while let Ok(Some(request)) = upstream.recv_timeout(Duration::from_secs(5)) {
                let _ = request.respond(Response::from_data(vec![b' '; 64 << 20]));
            }
        });
        let start = Instant::now();
        let relay = Relay::start(&url, start + Duration::from_millis(500)).unwrap();
        let address = relay.url.trim_start_matches("http://");
        let mut stalled_read = TcpStream::connect(address).unwrap();
        stalled_read
            .write_all(b"POST / HTTP/1.1\r\nContent-Length: 100\r\n\r\n{")
            .unwrap();
        let mut stalled_write = TcpStream::connect(address).unwrap();
        stalled_write
            .write_all(b"POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
            .unwrap();
        while relay.live.load(Ordering::SeqCst) > 0 {
            assert!(
                start.elapsed() < Duration::from_secs(3),
                "{} relay threads alive after the deadline",
                relay.live.load(Ordering::SeqCst)
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            start.elapsed() < Duration::from_millis(1500),
            "{:?}",
            start.elapsed()
        );
        // Both clients were still connected, neither had read anything.
        drop((stalled_read, stalled_write));
    }

    /// Reads one request off `stream`: its head and its Content-Length body.
    fn read_request(stream: &mut TcpStream) -> io::Result<()> {
        let mut head = Vec::new();
        let mut byte = [0u8];
        while !head.ends_with(b"\r\n\r\n") {
            if stream.read(&mut byte)? == 0 {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            head.push(byte[0]);
        }
        let length = String::from_utf8_lossy(&head)
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())?
            })
            .unwrap_or(0);
        stream.read_exact(&mut vec![0; length])
    }

    /// Astra R4-M2, Fable R5 L2: the relay reuses its upstream connection,
    /// and a reused connection whose upstream stops answering holds no relay
    /// thread past the deadline.
    #[test]
    fn a_reused_upstream_connection_ends_by_the_deadline() {
        let upstream = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/", upstream.local_addr().unwrap());
        let (second, reused) = std::sync::mpsc::channel();
        let holder = thread::spawn(move || {
            let mut connection = accept_within(&upstream, Duration::from_secs(5));
            read_request(&mut connection).unwrap();
            let reply = r#"{"result":"0x1"}"#;
            write!(
                connection,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            // The second request on the same connection, never answered.
            connection
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            second.send(read_request(&mut connection).is_ok()).unwrap();
            thread::sleep(Duration::from_secs(7));
        });
        // Past the connect timeout: in its last 5 s a request takes a
        // one-off agent, which reuses nothing.
        let start = Instant::now();
        let relay = Relay::start(&url, start + Duration::from_millis(5500)).unwrap();
        assert_eq!(
            rpc_result(&agent(), &relay.url, "eth_chainId", json!([])),
            Some(json!("0x1"))
        );
        let local_url = relay.url.clone();
        let client =
            thread::spawn(move || rpc_result(&agent(), &local_url, "eth_chainId", json!([])));
        assert_eq!(reused.recv_timeout(Duration::from_secs(5)), Ok(true));
        while relay.live.load(Ordering::SeqCst) > 0 {
            assert!(
                start.elapsed() < Duration::from_millis(6500),
                "{} relay threads alive after the deadline",
                relay.live.load(Ordering::SeqCst)
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(client.join().unwrap(), None);
        holder.join().unwrap();
    }

    /// With every worker slot held by a stalled client, the next request is
    /// answered 503 at once, and the relay still ends by the deadline.
    #[test]
    fn a_request_past_the_worker_slots_gets_503_at_once() {
        let start = Instant::now();
        let relay =
            Relay::start("http://192.0.2.1:9/", start + Duration::from_millis(1500)).unwrap();
        let address = relay.url.trim_start_matches("http://").to_owned();
        let stalled: Vec<_> = (0..RELAY_WORKERS)
            .map(|_| {
                let mut client = TcpStream::connect(&address).unwrap();
                client
                    .write_all(b"POST / HTTP/1.1\r\nContent-Length: 2\r\n")
                    .unwrap();
                client
            })
            .collect();
        while relay.live.load(Ordering::SeqCst) < RELAY_WORKERS + 1 {
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "the workers did not start"
            );
            thread::sleep(Duration::from_millis(5));
        }
        let asked = Instant::now();
        let mut extra = TcpStream::connect(&address).unwrap();
        extra
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reply = String::new();
        let _ = extra.read_to_string(&mut reply);
        assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
        assert!(
            asked.elapsed() < Duration::from_millis(500),
            "{:?}",
            asked.elapsed()
        );
        assert_eq!(relay.live.load(Ordering::SeqCst), RELAY_WORKERS + 1);
        while relay.live.load(Ordering::SeqCst) > 0 {
            assert!(
                start.elapsed() < Duration::from_millis(2500),
                "{} relay threads alive after the deadline",
                relay.live.load(Ordering::SeqCst)
            );
            thread::sleep(Duration::from_millis(10));
        }
        drop(stalled);
    }

    /// Astra R7: at the process-wide limit, a new relay answers 503 at once
    /// and raises one alert, however many requests come.
    #[test]
    fn at_the_process_wide_limit_a_relay_answers_503_and_alerts() {
        static FULL: Workers = Workers::new(2);
        let held = [FULL.take().unwrap(), FULL.take().unwrap()];
        let relay = Relay::start_in(
            "http://192.0.2.1:9/",
            Instant::now() + Duration::from_secs(5),
            &FULL,
        )
        .unwrap();
        for _ in 0..2 {
            let asked = Instant::now();
            let mut local = TcpStream::connect(relay.url.trim_start_matches("http://")).unwrap();
            local
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut reply = String::new();
            let _ = local.read_to_string(&mut reply);
            assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
            assert!(asked.elapsed() < Duration::from_millis(500));
        }
        assert_eq!(FULL.alerts.load(Ordering::SeqCst), 1);
        drop(held);
        assert_eq!(FULL.live.load(Ordering::SeqCst), 0);
    }

    /// A body over the bound is refused before anything reaches upstream.
    #[test]
    fn a_request_body_over_the_bound_is_refused() {
        let relay = Relay::start(
            "http://192.0.2.1:9/",
            Instant::now() + Duration::from_secs(5),
        )
        .unwrap();
        let mut local = TcpStream::connect(relay.url.trim_start_matches("http://")).unwrap();
        local
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        // The head alone is refused: a body the relay never reads would
        // reset the connection under its reply.
        write!(
            local,
            "POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
            MAX_RPC_REQUEST_BYTES + 1
        )
        .unwrap();
        let mut reply = String::new();
        let _ = local.read_to_string(&mut reply);
        assert!(reply.starts_with("HTTP/1.1 413 "), "{reply}");
    }

    #[test]
    fn the_relay_reads_only_a_post_with_a_length() {
        assert_eq!(body_length("POST / HTTP/1.1\r\nContent-Length: 7"), Ok(7));
        assert_eq!(body_length("POST / HTTP/1.1\r\ncontent-length:7"), Ok(7));
        assert_eq!(body_length("GET / HTTP/1.1\r\nContent-Length: 7"), Err(404));
        assert_eq!(
            body_length("POST /x HTTP/1.1\r\nContent-Length: 7"),
            Err(404)
        );
        assert_eq!(body_length("POST / HTTP/1.1"), Err(411));
        assert_eq!(
            body_length("POST / HTTP/1.1\r\nTransfer-Encoding: chunked"),
            Err(501)
        );
        assert_eq!(
            body_length(&format!(
                "POST / HTTP/1.1\r\nContent-Length: {}",
                MAX_RPC_REQUEST_BYTES + 1
            )),
            Err(413)
        );
    }
}
