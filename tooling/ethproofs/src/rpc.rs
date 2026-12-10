use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::parse::{BlockHash, block_hash};

/// An agent kept across calls, each of which, connect and host-name lookup
/// included, ends within [`RPC_TIMEOUT`].
pub fn agent() -> ureq::Agent {
    kept_agent(RPC_TIMEOUT)
}

/// The agent for a primary that has a fallback: each call, connect and
/// host-name lookup included, ends within [`PRIMARY_CALL_TIMEOUT`].
pub fn primary_agent() -> ureq::Agent {
    kept_agent(PRIMARY_CALL_TIMEOUT)
}

fn kept_agent(limit: Duration) -> ureq::Agent {
    builder(BoundedDns::Each(limit))
        .timeout_connect(limit)
        .timeout(limit)
        .build()
}

/// An agent used at once, whose every request, connect and host-name lookup
/// included, ends within `limit`. ureq's connect timeout (30 s by default)
/// otherwise outranks the request's.
fn agent_within(limit: Duration) -> ureq::Agent {
    builder(BoundedDns::By(Instant::now() + limit))
        .timeout_connect(limit)
        .timeout(limit)
        .build()
}

/// No redirects; host names resolved through `dns`.
fn builder(dns: BoundedDns) -> ureq::AgentBuilder {
    ureq::AgentBuilder::new().redirects(0).resolver(dns)
}

/// How long a host-name lookup may hold a call at most. ureq puts no
/// deadline on DNS: a hung resolver would hold head polling, a relay worker
/// or the publisher past every budget.
const DNS_WAIT: Duration = Duration::from_secs(2);
/// How long a resolved address is used before it is looked up again. While
/// a new lookup fails or is slow, the last addresses are still used.
const DNS_FRESH: Duration = Duration::from_secs(60);
/// Host names kept; the client resolves two, the primary's and the
/// fallback's.
const DNS_ENTRIES: usize = 8;

/// The resolver for every RPC agent: the cache in [`DNS`], its wait also
/// ending by the caller's deadline.
enum BoundedDns {
    /// An agent used at once: every lookup ends by this.
    By(Instant),
    /// An agent kept across calls: a lookup ends this long after it starts.
    Each(Duration),
}

impl ureq::Resolver for BoundedDns {
    fn resolve(&self, netloc: &str) -> io::Result<Vec<SocketAddr>> {
        #[cfg(test)]
        tests::RESOLVED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(netloc.to_owned());
        let by = match *self {
            Self::By(by) => by,
            Self::Each(limit) => Instant::now() + limit,
        };
        DNS.resolve(netloc, Some(by))
    }
}

static DNS: DnsCache = DnsCache::new(system_lookup, DNS_WAIT);

fn system_lookup(netloc: &str) -> io::Result<Vec<SocketAddr>> {
    #[cfg(test)]
    if netloc.starts_with(tests::HUNG) {
        thread::sleep(Duration::from_secs(5));
    }
    netloc.to_socket_addrs().map(Iterator::collect)
}

/// Host-name lookups with a bound on the wait: each runs on a thread of its
/// own, at most one at a time a name, and a caller waits at most `wait` for
/// it and never past its own deadline, and only when no address is known
/// yet. A lookup that outlives the
/// wait finishes in the background and fills the cache for later calls.
struct DnsCache {
    entries: Mutex<Vec<DnsEntry>>,
    done: Condvar,
    lookup: fn(&str) -> io::Result<Vec<SocketAddr>>,
    wait: Duration,
}

struct DnsEntry {
    netloc: String,
    /// The last addresses found, and when.
    found: Option<(Vec<SocketAddr>, Instant)>,
    /// A lookup thread is running.
    pending: bool,
}

impl DnsCache {
    const fn new(lookup: fn(&str) -> io::Result<Vec<SocketAddr>>, wait: Duration) -> Self {
        Self {
            entries: Mutex::new(Vec::new()),
            done: Condvar::new(),
            lookup,
            wait,
        }
    }

    fn resolve(&'static self, netloc: &str, by: Option<Instant>) -> io::Result<Vec<SocketAddr>> {
        if let Ok(address) = netloc.parse::<SocketAddr>() {
            return Ok(vec![address]);
        }
        let waited = Instant::now() + self.wait;
        let until = by.map_or(waited, |by| by.min(waited));
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        let index = match entries.iter().position(|entry| entry.netloc == netloc) {
            Some(index) => index,
            None => {
                if entries.len() >= DNS_ENTRIES {
                    entries.retain(|entry| entry.pending);
                }
                entries.push(DnsEntry {
                    netloc: netloc.to_owned(),
                    found: None,
                    pending: false,
                });
                entries.len() - 1
            }
        };
        let fresh = |entry: &DnsEntry| {
            entry
                .found
                .as_ref()
                .is_some_and(|(_, at)| at.elapsed() < DNS_FRESH)
        };
        if fresh(&entries[index]) {
            return Ok(entries[index]
                .found
                .as_ref()
                .map(|(found, _)| found.clone())
                .unwrap_or_default());
        }
        if !entries[index].pending {
            let name = netloc.to_owned();
            let started = thread::Builder::new()
                .name("rpc-dns".into())
                .spawn(move || {
                    let found = (self.lookup)(&name).ok().filter(|found| !found.is_empty());
                    let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(entry) = entries.iter_mut().find(|entry| entry.netloc == name) {
                        entry.pending = false;
                        if let Some(found) = found {
                            entry.found = Some((found, Instant::now()));
                        }
                    }
                    self.done.notify_all();
                });
            entries[index].pending = started.is_ok();
        }
        // Stale addresses are used at once while the lookup refreshes them.
        if let Some((found, _)) = &entries[index].found {
            return Ok(found.clone());
        }
        loop {
            let entry = entries.iter().find(|entry| entry.netloc == netloc);
            let (pending, found) = entry.map_or((false, None), |entry| {
                (
                    entry.pending,
                    entry.found.as_ref().map(|(found, _)| found.clone()),
                )
            });
            let remaining = until.saturating_duration_since(Instant::now());
            if !pending || remaining.is_zero() {
                // The last addresses found, even if stale, beat none.
                return found.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::TimedOut, "host name not resolved")
                });
            }
            entries = self
                .done
                .wait_timeout(entries, remaining)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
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

/// With a fallback, how long the primary has for a call before the fallback
/// gets it: [`PRIMARY_WITNESS_TIMEOUT`] for a witness, this for any other.
pub const PRIMARY_CALL_TIMEOUT: Duration = Duration::from_secs(1);
const PRIMARY_WITNESS_TIMEOUT: Duration = Duration::from_millis(2500);
/// The longest one relay call may wait on the fallback: [`FALLBACK_WITNESS_TIMEOUT`]
/// for a witness, this for any other. A fallback that accepts a call and
/// never answers costs at most this, not the stage deadline.
const FALLBACK_CALL_TIMEOUT: Duration = Duration::from_secs(5);
const FALLBACK_WITNESS_TIMEOUT: Duration = Duration::from_secs(10);
/// With a fallback, the relay's connect to the primary: short, so a call
/// with [`PRIMARY_CALL_TIMEOUT`] left still takes the pooled agent.
const PRIMARY_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);

/// The canonical hash at `number`, retried until `deadline`: one failed call
/// never decides, only a hash a node returns does. Every attempt, connect
/// included, ends by the deadline; `None` when none got an answer.
///
/// The primary decides whenever it returns a clean hash for `number`. With a
/// `fallback`, two primary attempts in a row without one, however they
/// failed (an error status, a rate limit, a JSON-RPC error, no such block,
/// no response, a timeout), hand the next try to the fallback, whose hash
/// counts only if it already has block `number + 1` built on it: a fallback
/// that has not moved past the height cannot vouch for it. Otherwise the
/// primary goes first again until the deadline. A primary that gave no
/// clean hash is suspect until it gives one again: its later lookups give
/// it one attempt of at most [`SUSPECT_ATTEMPT`] before each try of the
/// fallback, so an outage does not cost every post two full attempts. A
/// caller compares the hash with the block it holds and skips that block on
/// any difference, as for a reorg.
pub fn canonical_hash(
    url: &str,
    fallback: Option<&str>,
    number: u64,
    deadline: Instant,
) -> Option<BlockHash> {
    canonical_hash_within(url, fallback, number, deadline, RPC_TIMEOUT)
}

/// [`canonical_hash`] with `attempt` for each call.
fn canonical_hash_within(
    url: &str,
    fallback: Option<&str>,
    number: u64,
    deadline: Instant,
    attempt: Duration,
) -> Option<BlockHash> {
    let suspect = fallback.is_some() && Suspects::of(url);
    let (primary_attempt, misses_per_try) = if suspect {
        (attempt.min(SUSPECT_ATTEMPT), 1)
    } else {
        (attempt, 2)
    };
    // Primary attempts that gave no hash.
    let mut missed = 0u32;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        let limit = remaining.min(primary_attempt);
        if let Some(hash) = clean_header(&agent_within(limit), url, number)
            .and_then(|header| hash_in(&header, "hash"))
        {
            // Any clean hash ends the suspicion, from this lookup's own
            // retry or a primary-only lookup too.
            Suspects::set(url, false);
            return Some(hash);
        }
        missed += 1;
        if let Some(fallback) = fallback {
            if !suspect {
                Suspects::set(url, true);
            }
            if missed.is_multiple_of(misses_per_try)
                && let Some(hash) = ask_fallback(fallback, number, deadline, attempt)
            {
                return Some(hash);
            }
        }
        if Instant::now() + CANONICAL_RETRY >= deadline {
            return None;
        }
        eprintln!("Block {number}: canonical hash lookup failed, retrying");
        thread::sleep(CANONICAL_RETRY);
    }
}

/// A suspect primary's attempt before each try of the fallback.
const SUSPECT_ATTEMPT: Duration = Duration::from_secs(1);

/// Primaries that gave a canonical lookup no clean hash and have given none
/// since: one URL in practice, a bounded list in any case.
struct Suspects;

static SUSPECTS: Mutex<Vec<String>> = Mutex::new(Vec::new());
/// The most suspects kept; the oldest goes first.
const SUSPECTS_KEPT: usize = 64;

impl Suspects {
    fn of(url: &str) -> bool {
        SUSPECTS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .any(|suspect| suspect == url)
    }

    fn set(url: &str, suspect: bool) {
        let mut suspects = SUSPECTS.lock().unwrap_or_else(PoisonError::into_inner);
        suspects.retain(|known| known != url);
        if suspect {
            if suspects.len() >= SUSPECTS_KEPT {
                suspects.remove(0);
            }
            suspects.push(url.to_owned());
        }
    }
}

/// The fallback's hash for block `number`, once its block `number + 1` is
/// built on it: both calls end within one attempt and by the deadline.
fn ask_fallback(
    fallback: &str,
    number: u64,
    deadline: Instant,
    attempt: Duration,
) -> Option<BlockHash> {
    let until = deadline.min(Instant::now() + attempt);
    // Each call on an agent of its own: ureq's connect timeout is fixed per
    // agent, and a second connect must end by `until` too.
    let header = |number| {
        let left = until.saturating_duration_since(Instant::now());
        (!left.is_zero())
            .then(|| clean_header(&agent_within(left), fallback, number))
            .flatten()
    };
    let decided = if until <= Instant::now() {
        Err("was not asked: no time was left".to_owned())
    } else {
        match header(number).and_then(|header| hash_in(&header, "hash")) {
            None => Err("gave no hash".to_owned()),
            Some(hash) => {
                // The child must be a whole block: its own hash and its parent.
                let parent = number.checked_add(1).and_then(header).and_then(|child| {
                    hash_in(&child, "hash")?;
                    hash_in(&child, "parentHash")
                });
                match parent {
                    Some(parent) if parent == hash => Ok(hash),
                    Some(_) => {
                        Err("is not trusted: its next block is not built on its hash".into())
                    }
                    None => Err("is not trusted: it has no next block yet".into()),
                }
            }
        }
    };
    eprintln!(
        "ETHPROOFS RPC FAILOVER block {number} canonical hash: the primary gave no hash; the fallback {}",
        match &decided {
            Ok(_) => "answered, and has built on it",
            Err(why) => why,
        }
    );
    decided.ok()
}

/// `url`'s header for block `number` from a clean JSON-RPC reply: a 2xx
/// status, whole JSON, the request's id, no error, and a header at that
/// height. A reply carrying an error is never clean, even beside a
/// plausible result.
fn clean_header(agent: &ureq::Agent, url: &str, number: u64) -> Option<Value> {
    let request = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "eth_getBlockByNumber",
        "params": [format!("0x{number:x}"), false],
    });
    let response = agent
        .post(url)
        .set("Content-Type", "application/json")
        .send_string(&request.to_string())
        .ok()?;
    if !(200..300).contains(&response.status()) {
        return None;
    }
    let mut reply: Value = serde_json::from_reader(response.into_reader()).ok()?;
    // An `error` member, even null, means the reply is not a clean result.
    if reply["id"] != 1 || reply.get("error").is_some() {
        return None;
    }
    let header = reply.get_mut("result")?.take();
    (quantity(&header["number"])? == number).then_some(header)
}

/// The block hash in `header`'s `field`.
fn hash_in(header: &Value, field: &str) -> Option<BlockHash> {
    block_hash(header[field].as_str()?)
}

/// How long the start waits for both chain ids.
const CHAIN_CHECK_WAIT: Duration = Duration::from_secs(15);

/// Refuses, at start, a source positively on another chain than mainnet:
/// the fallback is idle until an outage, so a wrong one would otherwise go
/// unnoticed until then. Both are asked at once and the start waits at most
/// [`CHAIN_CHECK_WAIT`]; a source that does not answer by then is logged
/// and not refused, and an answer that arrives later prints an alert when
/// it is not mainnet.
pub fn check_fallback_chain(primary: &str, fallback: &str) -> Result<(), String> {
    check_chains((agent(), primary), (agent(), fallback), CHAIN_CHECK_WAIT)
}

fn check_chains(
    primary: (ureq::Agent, &str),
    fallback: (ureq::Agent, &str),
    wait: Duration,
) -> Result<(), String> {
    const MAINNET: u64 = 1;
    let until = Instant::now() + wait;
    let (sender, results) = std::sync::mpsc::channel();
    for (index, (agent, url)) in [primary, fallback].into_iter().enumerate() {
        let (sender, url) = (sender.clone(), url.to_owned());
        // Detached: a probe stuck past its agent's bounds (a pooled write,
        // a TLS handshake) must not hold the start.
        let _ = thread::Builder::new()
            .name("rpc-chain".into())
            .spawn(move || {
                let id =
                    rpc_result(&agent, &url, "eth_chainId", json!([])).and_then(|id| quantity(&id));
                // The start no longer waits: say so if the answer is wrong.
                if sender.send((index, id)).is_err()
                    && let Some(id) = id.filter(|id| *id != MAINNET)
                {
                    eprintln!(
                        "ETHPROOFS ALERT the {} RPC answered after the start's check: chain {id}, not mainnet",
                        ["primary", "fallback"][index]
                    );
                }
            });
    }
    drop(sender);
    let mut ids = [None, None];
    while let Ok((index, id)) =
        results.recv_timeout(until.saturating_duration_since(Instant::now()))
    {
        ids[index] = id;
    }
    // A late answer now fails to send, and its probe alerts.
    drop(results);
    for (id, name) in ids.into_iter().zip(["primary", "fallback"]) {
        match id {
            Some(id) if id != MAINNET => {
                return Err(format!("the {name} RPC is on chain {id}, not mainnet"));
            }
            Some(_) => {}
            None => eprintln!(
                "ETHPROOFS cannot read the {name} RPC's chain id at start; it is not checked"
            ),
        }
    }
    Ok(())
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
/// The JSON-RPC methods replay's `block` path sends (its `eth_getProof`
/// fallback included). Each only reads chain state, so sending one twice
/// changes nothing upstream.
const READ_METHODS: [&str; 6] = [
    "eth_chainId",
    "eth_blockNumber",
    "eth_getBlockByNumber",
    "debug_executionWitness",
    "eth_getProof",
    "eth_getCode",
];

/// The largest reply the relay holds while it decides whether a primary
/// with a fallback answered. A mainnet witness is tens of MiB.
const MAX_HELD_REPLY_BYTES: u64 = 256 << 20;
/// The largest failed reply kept to pass on should every source fail: a
/// JSON-RPC error is a few hundred bytes. A larger one is dropped at once,
/// so a worker holds at most one large body, the one it is reading.
const MAX_KEPT_FAILURE_BYTES: usize = 64 << 10;

/// Serve replay's JSON-RPC requests on loopback while `replay` runs.
/// Without a fallback, each forwarded request may run until the calling
/// stage's `deadline`, so the relay never cuts a request the stage still
/// waits for. Returning never waits for a request in flight, and every
/// thread of the relay ends by the deadline: each local read and write and
/// the upstream request are bounded by it.
///
/// With a `fallback`, a read call goes to the primary alone, which must
/// answer it within its per-call timeout; a call the primary fails (no
/// reply, an HTTP error, a JSON-RPC error or a null result) or does not
/// answer in time goes once to the fallback, within a per-call cap (see
/// [`fail_over`]). Any other call goes to the primary only. One read call
/// then has at most 2.5 + 10 + 10 s for a witness and 1 + 5 + 5 s for any
/// other, by design shorter than the stage: a call that no source answers
/// within that is failed (replay gets a 502), not held to the deadline.
pub(crate) fn with_relay<T>(
    upstream: &str,
    fallback: Option<&str>,
    deadline: Instant,
    replay: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, String> {
    let relay = Relay::start(upstream, fallback, deadline)?;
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
    fn start(upstream: &str, fallback: Option<&str>, deadline: Instant) -> Result<Self, String> {
        Self::start_in(upstream, fallback, deadline, &WORKERS)
    }

    fn start_in(
        upstream: &str,
        fallback: Option<&str>,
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
        // One agent an upstream: its pooled connections spare each request
        // a DNS lookup, a TCP connect and a TLS handshake.
        let upstreams = Arc::new(Upstreams {
            primary: Upstream::new(
                upstream,
                if fallback.is_some() {
                    PRIMARY_CONNECT_TIMEOUT
                } else {
                    RELAY_CONNECT_TIMEOUT
                },
            ),
            fallback: fallback.map(Upstream::fallback),
        });
        let stop = Arc::new(AtomicBool::new(false));
        let live = Arc::new(AtomicUsize::new(0));
        let accepting = Live::new(&live);
        let stopped = Arc::clone(&stop);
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
                    let upstreams = Arc::clone(&upstreams);
                    let _ = thread::Builder::new()
                        .name("rpc-relay".into())
                        .spawn(move || {
                            let _serving = serving;
                            let _ = serve(stream, &upstreams, deadline);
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

/// An agent with the relay's settings and a connect capped at `limit` and at
/// [`RELAY_CONNECT_TIMEOUT`], resolving through `dns`. Every agent has a
/// pool of its own, so a new one's first request opens a new connection.
fn relay_agent(limit: Duration, dns: BoundedDns) -> ureq::Agent {
    builder(dns)
        .timeout_connect(limit.min(RELAY_CONNECT_TIMEOUT))
        .build()
}

/// One upstream of a relay, with its pooled agent and that agent's connect
/// timeout.
struct Upstream {
    url: String,
    agent: ureq::Agent,
    connect: Duration,
}

impl Upstream {
    fn new(url: &str, connect: Duration) -> Self {
        Self {
            url: url.to_owned(),
            // Used only with at least `connect` left (see `send`); a host
            // lookup waits at most as long.
            agent: relay_agent(connect, BoundedDns::Each(connect)),
            connect,
        }
    }

    fn fallback(url: &str) -> Self {
        Self::new(url, RELAY_CONNECT_TIMEOUT)
    }
}

struct Upstreams {
    primary: Upstream,
    fallback: Option<Upstream>,
}

/// The kind of `error` when the upstream closed or reset the connection
/// before ureq returned a response head; `None` for any other error.
///
/// ureq 2.12.1 fails a request on a pooled connection the upstream closed in
/// one of three ways, each an `Io` error over an `io::Error` of these kinds:
/// - the check before reuse reads a reset and returns it instead of opening
///   a new connection (`unit.rs` 361-362);
/// - writing the body finds the connection reset or closed (`unit.rs` 281);
/// - reading the status line finds it closed: `ConnectionAborted` for no
///   byte at all, `ConnectionReset`, or `UnexpectedEof` for a TLS close
///   without `close_notify` (`response.rs` 577, 773-801).
///
/// ureq resends on its own only a request whose head failed to write
/// (`unit.rs` 264-277) or a body-less idempotent one (`unit.rs` 132-151,
/// 299-305), never this POST. A failed connect or TLS handshake is
/// `ConnectionFailed` and a timeout is `TimedOut`: neither is resent. A head
/// cut after its status line reads the same as no byte at all (`response.rs`
/// 583): ureq does not tell them apart.
fn closed_before_reply(error: &ureq::Error) -> Option<io::ErrorKind> {
    let ureq::Error::Transport(transport) = error else {
        return None;
    };
    if transport.kind() != ureq::ErrorKind::Io {
        return None;
    }
    let kind = std::error::Error::source(transport)?
        .downcast_ref::<io::Error>()?
        .kind();
    matches!(
        kind,
        io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::BrokenPipe
            | io::ErrorKind::UnexpectedEof
    )
    .then_some(kind)
}

/// Whether `body` is one JSON-RPC call to a method in [`READ_METHODS`]. A
/// batch, an unknown method or a repeated `method` key is never resent.
fn is_read_call(body: &[u8]) -> bool {
    read_method(body).is_some()
}

/// The method of a call [`is_read_call`] accepts.
fn read_method(body: &[u8]) -> Option<&'static str> {
    #[derive(serde::Deserialize)]
    struct Call {
        method: String,
    }
    let call = serde_json::from_slice::<Call>(body).ok()?;
    READ_METHODS
        .into_iter()
        .find(|method| *method == call.method)
}

/// Whether `body` is a JSON-RPC reply with a result: one JSON object, no
/// error member and a result that is not null (a node that lacks a block
/// answers `eth_getBlockByNumber` with null). serde would also read the
/// struct from an array, so the first byte must open an object.
fn has_result(body: &[u8]) -> bool {
    use serde::de::IgnoredAny;
    #[derive(serde::Deserialize)]
    struct Reply {
        #[serde(default)]
        result: Option<IgnoredAny>,
        #[serde(default)]
        error: Option<IgnoredAny>,
    }
    let object = body
        .iter()
        .find(|byte| !matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        == Some(&b'{');
    object
        && serde_json::from_slice::<Reply>(body)
            .is_ok_and(|reply| reply.result.is_some() && reply.error.is_none())
}

/// Whether `body` is a JSON-RPC 2.0 answer: `"jsonrpc":"2.0"`, an `id`, and
/// a `result` or an `error` object with a numeric `code`. Replay can act on
/// one (such as "block not found"), unlike an empty body, an HTML page, JSON
/// cut short or a gateway's own `{"error":"..."}`.
fn is_json_rpc_answer(body: &[u8]) -> bool {
    serde_json::from_slice::<Value>(body).is_ok_and(|reply| {
        reply["jsonrpc"] == "2.0"
            && reply.get("id").is_some()
            && (reply.get("result").is_some() || reply["error"]["code"].is_i64())
    })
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

fn serve(stream: TcpStream, upstreams: &Upstreams, deadline: Instant) -> io::Result<()> {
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

    let primary = &upstreams.primary;
    if let Some(fallback) = &upstreams.fallback
        && let Some(method) = read_method(&body)
    {
        return fail_over(&mut local, primary, fallback, method, &body);
    }
    match send(primary, &body, deadline)? {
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

/// Sends `body` to `upstream`, the whole reply due by `until`. The upstream
/// may close a pooled connection just as a request goes out on it: a read
/// call it dropped that way is sent once more, on a new connection, within
/// `until`. Nothing has been written to replay yet: a reply starts only from
/// a response head, which this error comes before. An error when no time is
/// left.
fn send(
    upstream: &Upstream,
    body: &[u8],
    until: Instant,
) -> io::Result<Result<ureq::Response, ureq::Error>> {
    let left = || {
        let remaining = until.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            Err(io::Error::new(io::ErrorKind::TimedOut, "relay deadline"))
        } else {
            Ok(remaining)
        }
    };
    let remaining = left()?;
    // The request timeout bounds the reply, its body included.
    let request = |agent: &ureq::Agent, remaining: Duration| {
        agent
            .post(&upstream.url)
            .timeout(remaining)
            .set("Content-Type", "application/json")
    };
    // ureq's connect timeout outranks the request's: near the deadline, a
    // one-off agent caps the connect, and its DNS wait, at what is left.
    let one_off =
        |remaining: Duration| relay_agent(remaining, BoundedDns::By(Instant::now() + remaining));
    let first = if remaining < upstream.connect {
        request(&one_off(remaining), remaining)
    } else {
        request(&upstream.agent, remaining)
    };
    let mut response = first.send_bytes(body);
    if let Err(error) = &response
        && let Some(kind) = closed_before_reply(error)
        && is_read_call(body)
        && let Ok(remaining) = left()
    {
        eprintln!(
            "ETHPROOFS RELAY RETRY upstream closed the connection before replying ({kind:?})"
        );
        response = request(&one_off(remaining), remaining).send_bytes(body);
    }
    Ok(response)
}

/// How an upstream failed a call, as replay is told when no upstream
/// answered.
#[derive(Debug, PartialEq)]
enum Failure {
    /// No reply in time, or none at all: 502.
    NoReply,
    /// An HTTP status other than 2xx, passed on.
    Status(u16),
    /// A small 2xx reply without a result, passed on as it came.
    Reply(u16, Vec<u8>),
    /// A reply that cannot be used or kept (too large, or a large one
    /// without a result): 502.
    Unusable(&'static str),
}

impl Failure {
    fn describe(&self) -> String {
        match self {
            Self::NoReply => "gave no reply".into(),
            Self::Status(status) => format!("answered HTTP {status}"),
            Self::Reply(..) => "answered without a result".into(),
            Self::Unusable(why) => format!("answered {why}"),
        }
    }
}

/// `body`'s reply from `upstream` by `until`, whole and with a result: its
/// status and bytes.
fn fetch(upstream: &Upstream, body: &[u8], until: Instant) -> Result<(u16, Vec<u8>), Failure> {
    let reply = match send(upstream, body, until) {
        Err(_) | Ok(Err(ureq::Error::Transport(_))) => return Err(Failure::NoReply),
        Ok(Err(ureq::Error::Status(status, _))) => return Err(Failure::Status(status)),
        Ok(Ok(reply)) if !(200..300).contains(&reply.status()) => return Err(Failure::Status(502)),
        Ok(Ok(reply)) => reply,
    };
    let status = reply.status();
    let mut bytes = Vec::new();
    reply
        .into_reader()
        .take(MAX_HELD_REPLY_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Failure::NoReply)?;
    if bytes.len() as u64 > MAX_HELD_REPLY_BYTES {
        return Err(Failure::Unusable("a reply over 256 MiB"));
    }
    if has_result(&bytes) {
        Ok((status, bytes))
    } else if bytes.len() <= MAX_KEPT_FAILURE_BYTES {
        Err(Failure::Reply(status, bytes))
    } else {
        Err(Failure::Unusable("a large reply without a result"))
    }
}

/// Serves a read call from the primary, or once from the fallback when the
/// primary fails it or does not answer within its per-call timeout. The
/// fallback's attempt ends within its own per-call cap, and leaves the
/// primary's per-call time before the deadline. When the fallback fails
/// too, a primary that gave no reply (its per-call timeout, or a connect
/// past its 500 ms cap) is asked once more with the 5 s connect, within the
/// same per-call cap as the fallback: a primary that hangs never holds the
/// call to the stage deadline. When all fail, replay gets a JSON-RPC
/// answer if a source gave one, the primary's first (such as "block not
/// found", which replay retries), else the primary's failure, or the
/// fallback's when the primary gave no reply: what it would have got from
/// either alone.
fn fail_over(
    local: &mut Local,
    primary: &Upstream,
    fallback: &Upstream,
    method: &str,
    body: &[u8],
) -> io::Result<()> {
    let (budget, fallback_cap) = if method == "debug_executionWitness" {
        (PRIMARY_WITNESS_TIMEOUT, FALLBACK_WITNESS_TIMEOUT)
    } else {
        (PRIMARY_CALL_TIMEOUT, FALLBACK_CALL_TIMEOUT)
    };
    let start = Instant::now();
    let failed = match fetch(primary, body, local.deadline.min(start + budget)) {
        Ok(answer) => return answer_with(local, Ok(answer)),
        Err(failed) => failed,
    };
    let timed_out = failed == Failure::NoReply && start.elapsed() >= budget;
    let reason = if timed_out {
        format!("gave no reply within {} ms", budget.as_millis())
    } else {
        failed.describe()
    };
    let asked = Instant::now();
    // The primary's per-call time stays in reserve for its second try,
    // unless less than that is left.
    let reserve = local
        .deadline
        .checked_sub(budget)
        .filter(|from| *from > asked)
        .unwrap_or(local.deadline);
    let second = match fetch(fallback, body, reserve.min(asked + fallback_cap)) {
        Ok(answer) => {
            eprintln!(
                "ETHPROOFS RELAY FAILOVER {method}: the primary {reason}; the fallback answered in {} ms",
                asked.elapsed().as_millis()
            );
            return answer_with(local, Ok(answer));
        }
        Err(second) => second,
    };
    let answers =
        |failure: &Failure| matches!(failure, Failure::Reply(_, body) if is_json_rpc_answer(body));
    let (first, outcome) = if failed == Failure::NoReply {
        let asked = Instant::now();
        let patient = Upstream::new(&primary.url, RELAY_CONNECT_TIMEOUT);
        match fetch(&patient, body, local.deadline.min(asked + fallback_cap)) {
            Ok(answer) => {
                eprintln!(
                    "ETHPROOFS RELAY FAILOVER {method}: the primary {reason}; the fallback {} too; the primary answered on a second try in {} ms",
                    second.describe(),
                    asked.elapsed().as_millis()
                );
                return answer_with(local, Ok(answer));
            }
            Err(again) => {
                let outcome = format!("; the primary {} on a second try", again.describe());
                (again, outcome)
            }
        }
    } else {
        (failed, String::new())
    };
    eprintln!(
        "ETHPROOFS RELAY FAILOVER {method}: the primary {reason}; the fallback {} too{outcome}",
        second.describe()
    );
    answer_with(
        local,
        Err(match (first, second) {
            (first, _) if answers(&first) => first,
            (_, second) if answers(&second) => second,
            (Failure::NoReply, second) => second,
            (first, _) => first,
        }),
    )
}

/// Writes a held answer, or a failure as replay would have got it.
fn answer_with(local: &mut Local, answer: Result<(u16, Vec<u8>), Failure>) -> io::Result<()> {
    let (status, bytes) = match answer {
        Ok(answer) => answer,
        Err(Failure::Reply(status, bytes)) => (status, bytes),
        Err(Failure::NoReply | Failure::Unusable(_)) => return local.status(502),
        Err(Failure::Status(status)) => return local.status(status),
    };
    write!(
        local,
        "HTTP/1.1 {status} Relay\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    )?;
    local.write_all(&bytes)?;
    local.flush()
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
            None,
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
            canonical_hash(url, None, 7, start + Duration::from_millis(800)),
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
            None,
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
            with_relay(&url, None, Instant::now() + deadline, |local_url| {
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
        let relay = Relay::start(&url, None, start + Duration::from_millis(500)).unwrap();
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
        read_body(stream).map(drop)
    }

    /// Reads one request off `stream` and returns its body.
    fn read_body(stream: &mut TcpStream) -> io::Result<Vec<u8>> {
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
        let mut body = vec![0; length];
        stream.read_exact(&mut body).map(|()| body)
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
        let relay = Relay::start(&url, None, start + Duration::from_millis(5500)).unwrap();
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
        let relay = Relay::start(
            "http://192.0.2.1:9/",
            None,
            start + Duration::from_millis(1500),
        )
        .unwrap();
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
            None,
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
            None,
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

    /// A keep-alive answer `{"result": result}`.
    fn answer(stream: &mut TcpStream, result: &str) {
        let reply = format!(r#"{{"result":"{result}"}}"#);
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{reply}",
            reply.len()
        )
        .unwrap();
    }

    /// Closes `stream` with a reset (RST) where a drop sends a FIN.
    #[cfg(unix)]
    fn reset(stream: TcpStream) {
        use std::os::fd::AsRawFd;
        let linger = libc::linger {
            l_onoff: 1,
            l_linger: 0,
        };
        // SAFETY: the descriptor is open for the call, and the value is a
        // `linger` of the length passed.
        let set = unsafe {
            libc::setsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_LINGER,
                (&raw const linger).cast(),
                size_of::<libc::linger>() as libc::socklen_t,
            )
        };
        assert_eq!(set, 0, "{}", io::Error::last_os_error());
    }

    /// A loopback upstream that hands each connection it accepts, with its
    /// index, to a script, and counts them.
    struct Upstream {
        url: String,
        accepted: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        thread: thread::JoinHandle<()>,
    }

    impl Upstream {
        fn start(mut script: impl FnMut(usize, TcpStream) + Send + 'static) -> Self {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            listener.set_nonblocking(true).unwrap();
            let url = format!("http://{}/", listener.local_addr().unwrap());
            let accepted = Arc::new(AtomicUsize::new(0));
            let stop = Arc::new(AtomicBool::new(false));
            let (count, stopped) = (Arc::clone(&accepted), Arc::clone(&stop));
            let thread = thread::spawn(move || {
                loop {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            stream.set_nonblocking(false).unwrap();
                            stream
                                .set_read_timeout(Some(Duration::from_secs(5)))
                                .unwrap();
                            script(count.fetch_add(1, Ordering::SeqCst), stream);
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                            if stopped.load(Ordering::SeqCst) {
                                return;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(error) => panic!("accept failed: {error}"),
                    }
                }
            });
            Self {
                url,
                accepted,
                stop,
                thread,
            }
        }

        /// The connections opened here so far, once the test is done with
        /// this upstream.
        fn connections_from_test(self) -> usize {
            self.stop.store(true, Ordering::SeqCst);
            self.thread.join().unwrap();
            self.accepted.load(Ordering::SeqCst)
        }

        /// The connections `relay` opened here, counted once every relay
        /// thread has ended.
        fn connections_from(self, relay: Relay) -> usize {
            let live = Arc::clone(&relay.live);
            drop(relay);
            let start = Instant::now();
            while live.load(Ordering::SeqCst) > 0 {
                assert!(
                    start.elapsed() < Duration::from_secs(5),
                    "relay threads alive"
                );
                thread::sleep(Duration::from_millis(5));
            }
            self.stop.store(true, Ordering::SeqCst);
            self.thread.join().unwrap();
            self.accepted.load(Ordering::SeqCst)
        }
    }

    const CHAIN_ID: &str = r#"{"jsonrpc":"2.0","id":1,"method":"eth_chainId","params":[]}"#;

    /// Sends `body` to the relay as replay does and returns the whole reply.
    fn call(relay: &Relay, body: &str) -> String {
        let mut local = TcpStream::connect(relay.url.trim_start_matches("http://")).unwrap();
        local
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        write!(
            local,
            "POST / HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut reply = Vec::new();
        let _ = local.read_to_end(&mut reply);
        String::from_utf8_lossy(&reply).into_owned()
    }

    /// Fable R6 L2: the upstream drops a kept-alive connection, while it is
    /// idle or just as the next request goes out on it. That request is sent
    /// once more on a new connection, and replay gets its answer.
    #[test]
    fn a_request_on_a_dropped_connection_is_resent_once() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Hangup {
            /// Reads the next request, then closes (FIN) without answering.
            CloseOnRequest,
            /// Resets (RST) once the next request has arrived.
            #[cfg(unix)]
            ResetOnRequest,
            /// Resets the idle connection before the next request is sent.
            #[cfg(unix)]
            ResetIdle,
        }
        for hangup in [
            Hangup::CloseOnRequest,
            #[cfg(unix)]
            Hangup::ResetOnRequest,
            #[cfg(unix)]
            Hangup::ResetIdle,
        ] {
            // A reset drops unread data, so the idle connection is reset
            // only once the relay has read the first answer.
            let (answered, go) = std::sync::mpsc::channel::<()>();
            let (done, reset_done) = std::sync::mpsc::channel::<()>();
            let upstream = Upstream::start(move |index, mut stream| {
                if index > 0 {
                    // Keep-alive: serve this connection until the relay
                    // closes it.
                    while read_request(&mut stream).is_ok() {
                        answer(&mut stream, &format!("0x{}", index + 1));
                    }
                    return;
                }
                read_request(&mut stream).unwrap();
                answer(&mut stream, "0x1");
                match hangup {
                    Hangup::CloseOnRequest => read_request(&mut stream).unwrap(),
                    #[cfg(unix)]
                    Hangup::ResetOnRequest => {
                        stream.peek(&mut [0]).unwrap();
                        reset(stream);
                    }
                    #[cfg(unix)]
                    Hangup::ResetIdle => {
                        go.recv_timeout(Duration::from_secs(5)).unwrap();
                        reset(stream);
                        done.send(()).unwrap();
                    }
                }
            });
            // Long enough that every request takes the relay's pooled agent.
            let relay = Relay::start(
                &upstream.url,
                None,
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            assert_eq!(
                rpc_result(&agent(), &relay.url, "eth_chainId", json!([])),
                Some(json!("0x1")),
                "{hangup:?}"
            );
            #[cfg(unix)]
            if hangup == Hangup::ResetIdle {
                answered.send(()).unwrap();
                reset_done.recv_timeout(Duration::from_secs(5)).unwrap();
                thread::sleep(Duration::from_millis(50));
            }
            assert_eq!(
                rpc_result(&agent(), &relay.url, "eth_blockNumber", json!([])),
                Some(json!("0x2")),
                "{hangup:?}"
            );
            // The resend's connection never joins the relay's pool: the next
            // request opens a third.
            assert_eq!(
                rpc_result(&agent(), &relay.url, "eth_chainId", json!([])),
                Some(json!("0x3")),
                "{hangup:?}"
            );
            assert_eq!(upstream.connections_from(relay), 3, "{hangup:?}");
        }
    }

    /// An upstream that drops every request unanswered gets it once more on
    /// a new connection; then replay gets the 502 it got before.
    #[test]
    fn a_dropped_request_is_resent_at_most_once() {
        let upstream = Upstream::start(|_, mut stream| read_request(&mut stream).unwrap());
        let relay = Relay::start(
            &upstream.url,
            None,
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        let reply = call(&relay, CHAIN_ID);
        assert!(reply.starts_with("HTTP/1.1 502 "), "{reply}");
        assert_eq!(upstream.connections_from(relay), 2);
    }

    /// A connection that fails before the request goes out is not a dropped
    /// request: a TLS handshake the upstream resets is not resent.
    #[cfg(unix)]
    #[test]
    fn a_reset_tls_handshake_is_not_resent() {
        let upstream = Upstream::start(|_, stream| {
            // The client hello arrived; reset with it unread.
            stream.peek(&mut [0]).unwrap();
            reset(stream);
        });
        let url = upstream.url.replacen("http://", "https://", 1);
        let relay = Relay::start(&url, None, Instant::now() + Duration::from_secs(30)).unwrap();
        let reply = call(&relay, CHAIN_ID);
        assert!(reply.starts_with("HTTP/1.1 502 "), "{reply}");
        assert_eq!(upstream.connections_from(relay), 1);
    }

    /// A call that is not one of replay's reads is never sent twice.
    #[test]
    fn a_dropped_call_that_is_not_a_read_is_not_resent() {
        let upstream = Upstream::start(|_, mut stream| read_request(&mut stream).unwrap());
        let relay = Relay::start(
            &upstream.url,
            None,
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        let reply = call(
            &relay,
            r#"{"jsonrpc":"2.0","id":1,"method":"eth_sendRawTransaction","params":["0x00"]}"#,
        );
        assert!(reply.starts_with("HTTP/1.1 502 "), "{reply}");
        assert_eq!(upstream.connections_from(relay), 1);
    }

    /// Once the upstream's reply has started, nothing is resent: a status
    /// line cut short is not a close before the reply, and a body cut short
    /// reaches replay cut short after its head, over one connection.
    #[test]
    fn a_reply_that_has_started_is_never_resent() {
        for (sent, relayed) in [
            ("HTTP/1.1 200", "HTTP/1.1 502 "),
            (
                "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"result\"",
                "HTTP/1.1 200 ",
            ),
        ] {
            let upstream = Upstream::start(move |_, mut stream| {
                read_request(&mut stream).unwrap();
                stream.write_all(sent.as_bytes()).unwrap();
            });
            let relay = Relay::start(
                &upstream.url,
                None,
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let reply = call(&relay, CHAIN_ID);
            assert!(reply.starts_with(relayed), "{reply}");
            if relayed.contains("200") {
                assert!(reply.ends_with("\r\n\r\n{\"result\""), "{reply}");
            }
            assert_eq!(upstream.connections_from(relay), 1, "{sent:?}");
        }
    }

    /// A resend gets only what is left of the stage deadline, so the relay's
    /// threads still end by it.
    #[test]
    fn a_resend_ends_by_the_stage_deadline() {
        let upstream = Upstream::start(|index, mut stream| {
            read_request(&mut stream).unwrap();
            // Drop the first request late; hold the resend past the deadline.
            thread::sleep(Duration::from_millis(if index == 0 { 1200 } else { 3000 }));
        });
        let start = Instant::now();
        let relay = Relay::start(&upstream.url, None, start + Duration::from_secs(2)).unwrap();
        let reply = call(&relay, CHAIN_ID);
        assert!(
            reply.is_empty() || reply.starts_with("HTTP/1.1 502 "),
            "{reply}"
        );
        assert!(
            start.elapsed() < Duration::from_millis(2600),
            "{:?}",
            start.elapsed()
        );
        while relay.live.load(Ordering::SeqCst) > 0 {
            assert!(
                start.elapsed() < Duration::from_millis(2600),
                "{} relay threads alive after the deadline",
                relay.live.load(Ordering::SeqCst)
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(upstream.connections_from(relay), 2);
    }

    /// Writes one keep-alive HTTP reply.
    fn reply(stream: &mut TcpStream, status: u16, body: &str) {
        let _ = write!(
            stream,
            "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
    }

    /// An upstream that answers every request on every connection with
    /// `status` and `body` after `delay`.
    fn serving(delay: Duration, status: u16, body: &'static str) -> Upstream {
        Upstream::start(move |_, mut stream| {
            thread::spawn(move || {
                while read_request(&mut stream).is_ok() {
                    thread::sleep(delay);
                    reply(&mut stream, status, body);
                }
            });
        })
    }

    const RESULT: &str = r#"{"jsonrpc":"2.0","id":1,"result":"0xfa11"}"#;
    const NOT_FOUND: &str =
        r#"{"jsonrpc":"2.0","id":1,"error":{"code":-32000,"message":"block not found"}}"#;
    const WITNESS: &str =
        r#"{"jsonrpc":"2.0","id":1,"method":"debug_executionWitness","params":["0x7"]}"#;

    /// The body of a relayed reply.
    fn body_of(reply: &str) -> &str {
        reply.split_once("\r\n\r\n").map_or("", |(_, body)| body)
    }

    /// A port with nothing listening: a connect is refused at once.
    fn refused() -> String {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        format!("http://{}/", listener.local_addr().unwrap())
    }

    /// A read call the primary fails goes to the fallback at once, whatever
    /// the failure: no connection, an HTTP error, a JSON-RPC error, a null
    /// result or a reply that is not JSON.
    #[test]
    fn a_failing_primary_hands_the_call_to_the_fallback_at_once() {
        for failure in [
            None,
            Some((503, "")),
            Some((200, NOT_FOUND)),
            Some((200, r#"{"jsonrpc":"2.0","id":1,"result":null}"#)),
            Some((200, "<html>")),
            Some((200, r#"["0x1"]"#)),
        ] {
            let (primary, primary_url) = match failure {
                None => (None, refused()),
                Some((status, body)) => {
                    let upstream = serving(Duration::ZERO, status, body);
                    let url = upstream.url.clone();
                    (Some(upstream), url)
                }
            };
            let fallback = serving(Duration::ZERO, 200, RESULT);
            let relay = Relay::start(
                &primary_url,
                Some(&fallback.url),
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let start = Instant::now();
            let reply = call(&relay, CHAIN_ID);
            assert!(reply.starts_with("HTTP/1.1 200 "), "{failure:?}: {reply}");
            assert_eq!(body_of(&reply), RESULT, "{failure:?}");
            assert!(
                start.elapsed() < Duration::from_millis(500),
                "{failure:?}: {:?}",
                start.elapsed()
            );
            match primary {
                Some(primary) => assert_eq!(primary.connections_from(relay), 1, "{failure:?}"),
                None => drop(relay),
            }
            assert_eq!(fallback.connections_from_test(), 1, "{failure:?}");
        }
    }

    /// A primary that does not answer within its per-call timeout loses the
    /// call to the fallback: 1 s for a small call, 2.5 s for a witness, and
    /// a witness answered within its longer timeout stays with the primary.
    #[test]
    fn a_primary_past_its_timeout_hands_the_call_to_the_fallback() {
        for (body, delay, budget, fallback_answers) in [
            (CHAIN_ID, 1500, PRIMARY_CALL_TIMEOUT, true),
            (WITNESS, 3500, PRIMARY_WITNESS_TIMEOUT, true),
            (WITNESS, 1500, PRIMARY_WITNESS_TIMEOUT, false),
        ] {
            let primary = serving(
                Duration::from_millis(delay),
                200,
                r#"{"jsonrpc":"2.0","id":1,"result":"0x9"}"#,
            );
            let fallback = serving(Duration::ZERO, 200, RESULT);
            let relay = Relay::start(
                &primary.url,
                Some(&fallback.url),
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let start = Instant::now();
            let reply = call(&relay, body);
            let took = start.elapsed();
            if fallback_answers {
                assert_eq!(body_of(&reply), RESULT, "{delay}");
                assert!(took >= budget, "{delay}: {took:?}");
                assert!(
                    took < budget + Duration::from_millis(500),
                    "{delay}: {took:?}"
                );
            } else {
                assert!(body_of(&reply).contains("0x9"), "{delay}: {reply}");
            }
            assert_eq!(primary.connections_from(relay), 1);
            assert_eq!(
                fallback.connections_from_test(),
                usize::from(fallback_answers),
                "{delay}"
            );
        }
    }

    /// A healthy primary answers everything: the fallback is never
    /// contacted. A call that is not a read never goes to the fallback,
    /// even when the primary fails it.
    #[test]
    fn a_healthy_primary_never_reaches_the_fallback() {
        let primary = serving(Duration::ZERO, 200, RESULT);
        let fallback = serving(Duration::ZERO, 200, RESULT);
        let relay = Relay::start(
            &primary.url,
            Some(&fallback.url),
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        for body in [CHAIN_ID, WITNESS, CHAIN_ID] {
            let reply = call(&relay, body);
            assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
            assert_eq!(body_of(&reply), RESULT);
        }
        let failing = serving(Duration::ZERO, 200, NOT_FOUND);
        let write_relay = Relay::start(
            &failing.url,
            Some(&fallback.url),
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        let reply = call(
            &write_relay,
            r#"{"jsonrpc":"2.0","id":1,"method":"eth_sendRawTransaction","params":["0x00"]}"#,
        );
        assert_eq!(body_of(&reply), NOT_FOUND);
        assert_eq!(failing.connections_from(write_relay), 1);
        assert!(primary.connections_from(relay) >= 1);
        assert_eq!(fallback.connections_from_test(), 0);
    }

    /// Both failing: replay gets the primary's own reply, as with no
    /// fallback, or the fallback's when the primary gave none; a 502 when
    /// neither replied.
    #[test]
    fn when_both_fail_replay_gets_a_json_rpc_answer_first() {
        let not_found = || serving(Duration::ZERO, 200, NOT_FOUND);
        let busy = || serving(Duration::ZERO, 429, "");
        for (primary, fallback, status, body) in [
            (Some(not_found()), Some(busy()), "200", NOT_FOUND),
            // An HTTP error from the primary gives way to the fallback's
            // JSON-RPC answer, which replay can act on (dry run E).
            (Some(busy()), Some(not_found()), "200", NOT_FOUND),
            (
                Some(busy()),
                Some(serving(Duration::ZERO, 503, "")),
                "429",
                "",
            ),
            // Astra R4 M2: a 200 body that is no JSON-RPC answer (an HTML
            // page, nothing) never outranks one.
            (
                Some(serving(Duration::ZERO, 200, "<html>busy</html>")),
                Some(not_found()),
                "200",
                NOT_FOUND,
            ),
            (
                Some(serving(Duration::ZERO, 200, "")),
                Some(not_found()),
                "200",
                NOT_FOUND,
            ),
            // Astra R5: an error that is no JSON-RPC error object (no
            // numeric code) is no answer, even inside an envelope.
            (
                Some(serving(
                    Duration::ZERO,
                    200,
                    r#"{"jsonrpc":"2.0","id":1,"error":"upstream unavailable"}"#,
                )),
                Some(not_found()),
                "200",
                NOT_FOUND,
            ),
            // Astra R5: a gateway's own error object is no JSON-RPC answer.
            (
                Some(serving(
                    Duration::ZERO,
                    200,
                    r#"{"error":"upstream unavailable"}"#,
                )),
                Some(not_found()),
                "200",
                NOT_FOUND,
            ),
            (Some(busy()), None, "429", ""),
            (None, Some(not_found()), "200", NOT_FOUND),
            (None, None, "502", ""),
        ] {
            let url = |upstream: &Option<Upstream>| {
                upstream.as_ref().map_or_else(refused, |up| up.url.clone())
            };
            let relay = Relay::start(
                &url(&primary),
                Some(&url(&fallback)),
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let reply = call(&relay, CHAIN_ID);
            assert!(
                reply.starts_with(&format!("HTTP/1.1 {status} ")),
                "{status}: {reply}"
            );
            assert_eq!(body_of(&reply), body, "{status}");
            drop(relay);
            for upstream in [primary, fallback].into_iter().flatten() {
                upstream.connections_from_test();
            }
        }
    }

    /// The fallback gets only what is left of the stage deadline, and every
    /// relay thread ends by it.
    #[test]
    fn a_failover_ends_by_the_stage_deadline() {
        let primary = serving(Duration::from_secs(4), 200, RESULT);
        let fallback = serving(Duration::from_secs(4), 200, RESULT);
        let start = Instant::now();
        let relay = Relay::start(
            &primary.url,
            Some(&fallback.url),
            start + Duration::from_millis(1800),
        )
        .unwrap();
        let reply = call(&relay, CHAIN_ID);
        assert!(
            reply.is_empty() || reply.starts_with("HTTP/1.1 502 "),
            "{reply}"
        );
        while relay.live.load(Ordering::SeqCst) > 0 {
            assert!(
                start.elapsed() < Duration::from_millis(2400),
                "{} relay threads alive after the deadline",
                relay.live.load(Ordering::SeqCst)
            );
            thread::sleep(Duration::from_millis(10));
        }
        // A second try at the primary gets nothing past the deadline.
        assert!((1..=2).contains(&primary.connections_from(relay)));
        assert_eq!(fallback.connections_from_test(), 1);
    }

    /// A fallback that accepts a call and never answers holds it only for
    /// its per-call cap: replay then gets the primary's error, or the
    /// primary's answer on its second try, not a stall until the deadline.
    #[test]
    fn a_hanging_fallback_holds_a_call_only_for_its_cap() {
        for (primary, delay, reply) in [(NOT_FOUND, 0, NOT_FOUND), (RESULT, 1500, RESULT)] {
            let primary = serving(Duration::from_millis(delay), 200, primary);
            let hanging = serving(Duration::from_secs(60), 200, RESULT);
            let relay = Relay::start(
                &primary.url,
                Some(&hanging.url),
                Instant::now() + Duration::from_secs(60),
            )
            .unwrap();
            let start = Instant::now();
            let answer = call(&relay, CHAIN_ID);
            let took = start.elapsed();
            assert_eq!(body_of(&answer), reply, "{answer}");
            let least = if delay == 0 {
                FALLBACK_CALL_TIMEOUT
            } else {
                PRIMARY_CALL_TIMEOUT + FALLBACK_CALL_TIMEOUT + Duration::from_millis(delay)
            };
            assert!(took >= least, "{delay}: {took:?}");
            assert!(
                took < least + Duration::from_millis(800),
                "{delay}: {took:?}"
            );
            drop(relay);
            primary.connections_from_test();
            hanging.connections_from_test();
        }
    }

    /// The fallback's attempt leaves the primary its per-call time before
    /// the deadline: a primary that was slow once and the fallback hangs,
    /// with 4 s left, still answers on its second try.
    #[test]
    fn a_hanging_fallback_leaves_the_primary_time_for_its_second_try() {
        let primary = Upstream::start(|index, mut stream| {
            thread::spawn(move || {
                while read_request(&mut stream).is_ok() {
                    if index == 0 {
                        thread::sleep(Duration::from_millis(1500));
                    }
                    reply(&mut stream, 200, RESULT);
                }
            });
        });
        let hanging = serving(Duration::from_secs(60), 200, RESULT);
        let start = Instant::now();
        let relay = Relay::start(
            &primary.url,
            Some(&hanging.url),
            start + Duration::from_secs(4),
        )
        .unwrap();
        let answer = call(&relay, CHAIN_ID);
        assert_eq!(body_of(&answer), RESULT, "{answer}");
        assert!(
            start.elapsed() < Duration::from_millis(3600),
            "{:?}",
            start.elapsed()
        );
        assert_eq!(primary.connections_from(relay), 2);
        hanging.connections_from_test();
    }

    /// A primary that only ran out of its per-call timeout is asked once
    /// more when the fallback fails too: a fallback that refuses or errors
    /// never costs a call the primary would have answered without one.
    #[test]
    fn a_slow_primary_is_asked_again_when_the_fallback_fails() {
        for fallback in [None, Some(serving(Duration::ZERO, 200, NOT_FOUND))] {
            let primary = serving(Duration::from_millis(1500), 200, RESULT);
            let fallback_url = fallback.as_ref().map_or_else(refused, |up| up.url.clone());
            let relay = Relay::start(
                &primary.url,
                Some(&fallback_url),
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let start = Instant::now();
            let reply = call(&relay, CHAIN_ID);
            assert_eq!(body_of(&reply), RESULT, "{reply}");
            assert!(
                start.elapsed() >= PRIMARY_CALL_TIMEOUT + Duration::from_millis(1500),
                "{:?}",
                start.elapsed()
            );
            assert_eq!(primary.connections_from(relay), 2);
            if let Some(fallback) = fallback {
                assert_eq!(fallback.connections_from_test(), 1);
            }
        }
    }

    /// Fable R2 M2: a primary that accepts a call and never answers gets
    /// its second try within the fallback's per-call cap, not the stage
    /// deadline: replay gets the fallback's "block not found" in time to
    /// retry, and the call ends by the cap.
    #[test]
    fn a_hanging_primary_holds_its_second_try_only_for_the_cap() {
        let hanging = serving(Duration::from_secs(60), 200, RESULT);
        let fallback = serving(Duration::ZERO, 200, NOT_FOUND);
        let relay = Relay::start(
            &hanging.url,
            Some(&fallback.url),
            Instant::now() + Duration::from_secs(60),
        )
        .unwrap();
        let start = Instant::now();
        let answer = call(&relay, CHAIN_ID);
        let took = start.elapsed();
        assert_eq!(body_of(&answer), NOT_FOUND, "{answer}");
        assert!(
            took >= PRIMARY_CALL_TIMEOUT + FALLBACK_CALL_TIMEOUT,
            "{took:?}"
        );
        assert!(
            took < PRIMARY_CALL_TIMEOUT + FALLBACK_CALL_TIMEOUT + Duration::from_millis(800),
            "{took:?}"
        );
        drop(relay);
        hanging.connections_from_test();
        assert_eq!(fallback.connections_from_test(), 1);
    }

    /// A primary that gave no reply for any reason, not only its per-call
    /// timeout, gets its second try when the fallback fails: here it drops
    /// the call and the relay's resend before answering a third connection.
    #[test]
    fn a_primary_that_gave_no_reply_gets_its_second_try() {
        let primary = Upstream::start(|index, mut stream| {
            if index < 2 {
                let _ = read_request(&mut stream);
                return;
            }
            thread::spawn(move || {
                while read_request(&mut stream).is_ok() {
                    reply(&mut stream, 200, RESULT);
                }
            });
        });
        let relay = Relay::start(
            &primary.url,
            Some(&refused()),
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        let answer = call(&relay, CHAIN_ID);
        assert_eq!(body_of(&answer), RESULT, "{answer}");
        assert_eq!(primary.connections_from(relay), 3);
    }

    /// A large failed reply is not kept while the fallback is asked:
    /// when every source fails, replay gets a 502, not that body. A small
    /// one (a JSON-RPC error) is still passed on.
    #[test]
    fn a_large_failed_reply_is_dropped_at_once() {
        let large: &'static str = format!(
            r#"{{"jsonrpc":"2.0","id":1,"error":{{"code":-1,"message":"{}"}}}}"#,
            "x".repeat(MAX_KEPT_FAILURE_BYTES)
        )
        .leak();
        for (body, status) in [(large, "502"), (NOT_FOUND, "200")] {
            let primary = serving(Duration::ZERO, 200, body);
            let fallback = serving(Duration::ZERO, 503, "");
            let relay = Relay::start(
                &primary.url,
                Some(&fallback.url),
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let answer = call(&relay, CHAIN_ID);
            assert!(
                answer.starts_with(&format!("HTTP/1.1 {status} ")),
                "{}",
                &answer[..40.min(answer.len())]
            );
            if status == "200" {
                assert_eq!(body_of(&answer), NOT_FOUND);
            }
            primary.connections_from(relay);
            fallback.connections_from_test();
        }
        let primary = serving(Duration::ZERO, 200, large);
        let failed = fetch(
            &super::Upstream::new(&primary.url, RELAY_CONNECT_TIMEOUT),
            CHAIN_ID.as_bytes(),
            Instant::now() + Duration::from_secs(5),
        );
        assert_eq!(
            failed,
            Err(Failure::Unusable("a large reply without a result"))
        );
        primary.connections_from_test();
    }

    /// Without a fallback the relay is today's: a JSON-RPC error reaches
    /// replay as it came, and a slow call is not cut at the primary's
    /// per-call timeout.
    #[test]
    fn without_a_fallback_every_reply_passes_through() {
        for (delay, body) in [(0, NOT_FOUND), (1500, RESULT)] {
            let primary = serving(Duration::from_millis(delay), 200, body);
            let relay =
                Relay::start(&primary.url, None, Instant::now() + Duration::from_secs(30)).unwrap();
            let reply = call(&relay, CHAIN_ID);
            assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
            assert_eq!(body_of(&reply), body);
            assert_eq!(primary.connections_from(relay), 1);
        }
    }

    /// The primary decides whenever it gives a clean hash, even a slow one
    /// within its 5 s attempt (Astra's case: the primary has moved to B and
    /// answers in 2 s, a fallback still says A): the fallback is never asked.
    #[test]
    fn a_primary_that_gives_a_hash_decides_alone() {
        for delay in [0, 2000] {
            let primary = serving(Duration::from_millis(delay), 200, header_of("b"));
            let stale = chain(|_, number| block_reply(number, 'a', 'a'));
            let start = Instant::now();
            let hash = canonical_hash(
                &primary.url,
                Some(&stale.url),
                7,
                start + Duration::from_secs(10),
            );
            assert_eq!(hash.map(|hash| hash[0]), Some(0xbb), "{delay}");
            assert!(
                start.elapsed() < Duration::from_millis(delay + 600),
                "{:?}",
                start.elapsed()
            );
            assert_eq!(stale.connections_from_test(), 0, "{delay}");
            assert_eq!(primary.connections_from_test(), 1, "{delay}");
        }
    }

    /// Astra R3 L1: a reply that carries an error, or answers another
    /// request's id, is never a clean hash, even beside a plausible header.
    #[test]
    fn a_reply_with_an_error_or_another_id_is_never_a_hash() {
        let result = r#""result":{"number":"0x7","hash":"0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}"#;
        for (case, body) in [
            (
                "error",
                format!(
                    r#"{{"jsonrpc":"2.0","id":1,"error":{{"code":-32000,"message":"x"}},{result}}}"#
                ),
            ),
            (
                "another id",
                format!(r#"{{"jsonrpc":"2.0","id":2,{result}}}"#),
            ),
            ("no id", format!(r#"{{"jsonrpc":"2.0",{result}}}"#)),
        ] {
            let primary = serving(Duration::ZERO, 200, body.leak());
            let start = Instant::now();
            let found = canonical_hash(&primary.url, None, 7, start + Duration::from_millis(700));
            assert_eq!(found, None, "{case}");
            assert!(primary.connections_from_test() >= 1, "{case}");
        }
        // The same header in a clean reply is a hash.
        let primary = serving(Duration::ZERO, 200, header_of("b"));
        let found = canonical_hash(
            &primary.url,
            None,
            7,
            Instant::now() + Duration::from_millis(700),
        );
        assert_eq!(found.map(|found| found[0]), Some(0xbb));
        primary.connections_from_test();
    }

    /// Astra R4 L1, L2: a child without a hash of its own vouches for
    /// nothing, and an `error: null` member makes a reply unclean.
    #[test]
    fn a_child_without_a_hash_or_an_error_member_is_not_clean() {
        let no_child_hash = chain(|_, number| match number {
            7 => block_reply(7, 'b', '6'),
            8 => format!(
                r#"{{"jsonrpc":"2.0","id":1,"result":{{"number":"0x8","parentHash":"0x{}"}}}}"#,
                "b".repeat(64)
            ),
            _ => NO_BLOCK.into(),
        });
        let refused = refused();
        Suspects::set(&refused, false);
        let found = canonical_hash_within(
            &refused,
            Some(&no_child_hash.url),
            7,
            Instant::now() + Duration::from_millis(1200),
            Duration::from_millis(300),
        );
        assert_eq!(found, None);
        no_child_hash.connections_from_test();
        let null_error = serving(
            Duration::ZERO,
            200,
            header_of("b")
                .replace(r#""id":1,"#, r#""id":1,"error":null,"#)
                .leak(),
        );
        let found = canonical_hash(
            &null_error.url,
            None,
            7,
            Instant::now() + Duration::from_millis(700),
        );
        assert_eq!(found, None);
        null_error.connections_from_test();
    }

    /// A header reply for `number`, its hash every byte `hash` and its
    /// parent's every byte `parent`.
    fn block_reply(number: u64, hash: char, parent: char) -> String {
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"result":{{"number":"0x{number:x}","hash":"0x{}","parentHash":"0x{}"}}}}"#,
            hash.to_string().repeat(64),
            parent.to_string().repeat(64)
        )
    }

    const NO_BLOCK: &str = r#"{"jsonrpc":"2.0","id":1,"result":null}"#;

    /// A node that answers each `eth_getBlockByNumber` with `answer(the
    /// connection's index, the block number asked)`.
    fn chain(answer: impl Fn(usize, u64) -> String + Send + Sync + 'static) -> Upstream {
        let answer = Arc::new(answer);
        Upstream::start(move |index, mut stream| {
            let answer = Arc::clone(&answer);
            thread::spawn(move || {
                while let Ok(body) = read_body(&mut stream) {
                    let asked = serde_json::from_slice::<Value>(&body)
                        .ok()
                        .and_then(|call| quantity(&call["params"][0]))
                        .unwrap_or(0);
                    reply(&mut stream, 200, &answer(index, asked));
                }
            });
        })
    }

    /// A fallback that has block 8 built on its block 7 (hash `b`).
    fn moved_on() -> Upstream {
        chain(|_, number| match number {
            7 => block_reply(7, 'b', '6'),
            8 => block_reply(8, 'c', 'b'),
            _ => NO_BLOCK.into(),
        })
    }

    /// A fallback still at block 7 (hash `b`): it has no block 8.
    fn at_the_tip() -> Upstream {
        chain(|_, number| match number {
            7 => block_reply(7, 'b', '6'),
            _ => NO_BLOCK.into(),
        })
    }

    /// A fallback whose block 8 is built on another block 7.
    fn on_another_branch() -> Upstream {
        chain(|_, number| match number {
            7 => block_reply(7, 'b', '6'),
            8 => block_reply(8, 'c', 'd'),
            _ => NO_BLOCK.into(),
        })
    }

    /// An upstream that writes `raw` on every connection once it has read
    /// the request, then closes it.
    fn writing(raw: &'static str) -> Upstream {
        Upstream::start(move |_, mut stream| {
            if read_request(&mut stream).is_ok() {
                let _ = stream.write_all(raw.as_bytes());
            }
        })
    }

    /// A header for block 7 with every hash byte `byte`.
    fn header_of(byte: &str) -> &'static str {
        format!(
            r#"{{"jsonrpc":"2.0","id":1,"result":{{"number":"0x7","hash":"0x{}"}}}}"#,
            byte.repeat(64)
        )
        .leak()
    }

    /// Every way a primary can fail to give a clean hash, however it
    /// failed: an HTTP answer without one, or no answer at all.
    fn failing_primaries() -> Vec<(&'static str, String, Option<Upstream>)> {
        let up =
            |case: &'static str, upstream: Upstream| (case, upstream.url.clone(), Some(upstream));
        let silent = || {
            Upstream::start(|_, mut stream| {
                thread::spawn(move || {
                    let _ = read_request(&mut stream);
                    thread::sleep(Duration::from_secs(3));
                });
            })
        };
        let silent_tls = Upstream::start(|_, stream| {
            thread::spawn(move || {
                thread::sleep(Duration::from_secs(3));
                drop(stream);
            });
        });
        let closed_tls = Upstream::start(|_, stream| drop(stream));
        vec![
            up("500", serving(Duration::ZERO, 500, "")),
            up("503", serving(Duration::ZERO, 503, "")),
            up("429", serving(Duration::ZERO, 429, "")),
            up("not found", serving(Duration::ZERO, 200, NOT_FOUND)),
            up("null", serving(Duration::ZERO, 200, NO_BLOCK)),
            up("not json", serving(Duration::ZERO, 200, "{")),
            up(
                "another height",
                serving(
                    Duration::ZERO,
                    200,
                    header_of("b").replace("0x7", "0x8").leak(),
                ),
            ),
            // A body cut short: 100 bytes announced, 10 sent, then closed.
            up(
                "cut body",
                writing("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n{\"jsonrpc\""),
            ),
            // Astra R3 H1: a status line, then the head cut.
            up("cut head", writing("HTTP/1.1 200 OK\r\n")),
            up("not http", writing("garbage\r\n\r\n")),
            up(
                "status line over 100 KiB",
                writing(format!("HTTP/1.1 200 {}\r\n\r\n", "x".repeat(101 << 10)).leak()),
            ),
            ("refused", refused(), None),
            up("closed at once", Upstream::start(|_, stream| drop(stream))),
            up(
                "closed after reading",
                Upstream::start(|_, mut stream| {
                    let _ = read_request(&mut stream);
                }),
            ),
            up("silent", silent()),
            (
                "tls closed",
                closed_tls.url.replace("http://", "https://"),
                Some(closed_tls),
            ),
            (
                "tls silent",
                silent_tls.url.replace("http://", "https://"),
                Some(silent_tls),
            ),
        ]
    }

    /// Fable R3 M1: whatever way the primary fails, two misses in a row
    /// hand the lookup to a fallback that has built block 8 on its block 7,
    /// and the post goes out.
    #[test]
    fn a_failing_primary_hands_the_hash_to_a_fallback_that_built_on_it() {
        for (case, url, primary) in failing_primaries() {
            let fallback = moved_on();
            // A port reused from an earlier test must not start suspect.
            Suspects::set(&url, false);
            let start = Instant::now();
            let found = canonical_hash_within(
                &url,
                Some(&fallback.url),
                7,
                start + Duration::from_secs(5),
                Duration::from_millis(400),
            );
            assert_eq!(found.map(|found| found[0]), Some(0xbb), "{case}");
            assert!(
                start.elapsed() < Duration::from_millis(1800),
                "{case}: {:?}",
                start.elapsed()
            );
            // Block 7, then block 8, each on a connection of its own.
            assert_eq!(fallback.connections_from_test(), 2, "{case}");
            if let Some(primary) = primary {
                assert_eq!(primary.connections_from_test(), 2, "{case}");
            }
        }
    }

    /// Astra R3 H1: a fallback that has not moved past the height, or whose
    /// next block is on another branch, is asked but never trusted, however
    /// the primary failed: the lookup ends without a hash and the post is
    /// skipped.
    #[test]
    fn a_fallback_that_has_not_built_on_the_block_is_never_trusted() {
        // One case of each kind, to keep the test short.
        let kept = ["503", "429", "cut head", "refused", "silent", "tls silent"];
        for (case, url, primary) in failing_primaries() {
            if !kept.contains(&case) {
                primary.map(Upstream::connections_from_test);
                continue;
            }
            for (fallback_case, fallback) in [
                ("at the tip", at_the_tip()),
                ("another branch", on_another_branch()),
            ] {
                let start = Instant::now();
                let found = canonical_hash_within(
                    &url,
                    Some(&fallback.url),
                    7,
                    start + Duration::from_millis(1500),
                    Duration::from_millis(400),
                );
                assert_eq!(found, None, "{case}, {fallback_case}");
                assert!(
                    start.elapsed() < Duration::from_millis(2100),
                    "{case}, {fallback_case}: {:?}",
                    start.elapsed()
                );
                // Asked for blocks 7 and 8 at least once.
                assert!(
                    fallback.connections_from_test() >= 2,
                    "{case}, {fallback_case}"
                );
            }
            if let Some(primary) = primary {
                assert!(primary.connections_from_test() >= 2, "{case}");
            }
        }
    }

    /// A primary that gave no hash is suspect: the next lookup gives it
    /// one short attempt before the fallback, not two full ones, until it
    /// gives a clean hash again.
    #[test]
    fn a_suspect_primary_gets_one_short_attempt_until_it_answers() {
        // Silent on its first three connections, then healthy.
        let primary = Upstream::start(|index, mut stream| {
            thread::spawn(move || {
                if index < 3 {
                    let _ = read_request(&mut stream);
                    thread::sleep(Duration::from_secs(4));
                } else {
                    while read_request(&mut stream).is_ok() {
                        reply(&mut stream, 200, header_of("b"));
                    }
                }
            });
        });
        let fallback = moved_on();
        Suspects::set(&primary.url, false);
        let lookup = || {
            let start = Instant::now();
            let found = canonical_hash_within(
                &primary.url,
                Some(&fallback.url),
                7,
                start + Duration::from_secs(10),
                Duration::from_secs(2),
            );
            assert_eq!(found.map(|found| found[0]), Some(0xbb));
            start.elapsed()
        };
        // Two full attempts, then the fallback.
        let first = lookup();
        assert!(first >= Duration::from_millis(4400), "{first:?}");
        assert!(Suspects::of(&primary.url));
        // One short attempt, then the fallback.
        let second = lookup();
        assert!(
            second >= SUSPECT_ATTEMPT && second < SUSPECT_ATTEMPT + Duration::from_millis(600),
            "{second:?}"
        );
        // A clean hash from the primary ends the suspicion.
        let third = lookup();
        assert!(third < Duration::from_millis(500), "{third:?}");
        assert!(!Suspects::of(&primary.url));
        assert_eq!(fallback.connections_from_test(), 4);
        assert_eq!(primary.connections_from_test(), 4);
    }

    /// Astra R4 M1: a lookup that misses once and then gets a clean hash
    /// from the primary on its retry leaves the primary trusted.
    #[test]
    fn a_clean_retry_clears_the_suspicion() {
        let primary = Upstream::start(|index, mut stream| {
            thread::spawn(move || {
                while read_request(&mut stream).is_ok() {
                    if index == 0 {
                        reply(&mut stream, 503, "");
                    } else {
                        reply(&mut stream, 200, header_of("b"));
                    }
                }
            });
        });
        let fallback = moved_on();
        Suspects::set(&primary.url, false);
        let found = canonical_hash_within(
            &primary.url,
            Some(&fallback.url),
            7,
            Instant::now() + Duration::from_secs(5),
            Duration::from_millis(400),
        );
        assert_eq!(found.map(|found| found[0]), Some(0xbb));
        assert!(!Suspects::of(&primary.url));
        assert_eq!(fallback.connections_from_test(), 0);
        assert_eq!(primary.connections_from_test(), 2);
    }

    /// The primary goes first again after a fallback that could not vouch,
    /// and the fallback is asked again after every second miss: here its
    /// block 8 arrives between the two rounds.
    #[test]
    fn the_fallback_is_asked_again_after_every_second_primary_miss() {
        let primary = Upstream::start(|index, mut stream| {
            if index % 2 == 1 {
                thread::spawn(move || {
                    while read_request(&mut stream).is_ok() {
                        reply(&mut stream, 503, "");
                    }
                });
            }
        });
        let fallback = chain(|index, number| match number {
            7 => block_reply(7, 'b', '6'),
            8 if index > 1 => block_reply(8, 'c', 'b'),
            _ => NO_BLOCK.into(),
        });
        Suspects::set(&primary.url, false);
        let found = canonical_hash_within(
            &primary.url,
            Some(&fallback.url),
            7,
            Instant::now() + Duration::from_secs(5),
            Duration::from_millis(400),
        );
        assert_eq!(found.map(|found| found[0]), Some(0xbb));
        // Blocks 7 and 8 (none yet), then 7 and 8 again.
        assert_eq!(fallback.connections_from_test(), 4);
        // Dropped, answered 503, fallback; dropped, answered 503, fallback.
        assert_eq!(primary.connections_from_test(), 4);
    }

    /// A fallback's host-name lookup holds a call at most its wait: a hung
    /// resolver gets one thread, later calls do not start another, and its
    /// late answer fills the cache. An address needs no lookup.
    #[test]
    fn a_slow_host_lookup_holds_a_call_only_for_its_wait() {
        static LOOKUPS: AtomicUsize = AtomicUsize::new(0);
        fn slow(_: &str) -> io::Result<Vec<SocketAddr>> {
            LOOKUPS.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(700));
            Ok(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, 8545))])
        }
        static CACHE: DnsCache = DnsCache::new(slow, Duration::from_millis(150));
        for _ in 0..2 {
            let start = Instant::now();
            let error = CACHE.resolve("node.example:443", None).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::TimedOut);
            assert!(
                start.elapsed() < Duration::from_millis(400),
                "{:?}",
                start.elapsed()
            );
        }
        assert_eq!(LOOKUPS.load(Ordering::SeqCst), 1);
        thread::sleep(Duration::from_millis(800));
        let start = Instant::now();
        assert_eq!(
            CACHE.resolve("node.example:443", None).unwrap(),
            [SocketAddr::from((Ipv4Addr::LOCALHOST, 8545))]
        );
        assert!(start.elapsed() < Duration::from_millis(50));
        assert_eq!(LOOKUPS.load(Ordering::SeqCst), 1);
        // Stale: used at once while a new lookup runs.
        CACHE.entries.lock().unwrap()[0].found.as_mut().unwrap().1 -= DNS_FRESH;
        let start = Instant::now();
        assert!(CACHE.resolve("node.example:443", None).is_ok());
        assert!(start.elapsed() < Duration::from_millis(50));
        // The refresh counts once its thread runs.
        thread::sleep(Duration::from_millis(100));
        assert_eq!(LOOKUPS.load(Ordering::SeqCst), 2);
        assert_eq!(
            CACHE.resolve("127.0.0.1:9", None).unwrap(),
            [SocketAddr::from((Ipv4Addr::LOCALHOST, 9))]
        );
        assert_eq!(LOOKUPS.load(Ordering::SeqCst), 2);
    }

    /// A lookup that ends inside the wait wakes its caller at once (Fable
    /// R2 L8: only lookups that outlived the wait were covered).
    #[test]
    fn a_host_lookup_that_ends_in_time_wakes_its_caller() {
        fn quick(_: &str) -> io::Result<Vec<SocketAddr>> {
            thread::sleep(Duration::from_millis(100));
            Ok(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, 8545))])
        }
        static CACHE: DnsCache = DnsCache::new(quick, Duration::from_secs(2));
        let start = Instant::now();
        assert_eq!(
            CACHE.resolve("node.example:443", None).unwrap(),
            [SocketAddr::from((Ipv4Addr::LOCALHOST, 8545))]
        );
        assert!(
            start.elapsed() < Duration::from_millis(600),
            "{:?}",
            start.elapsed()
        );
    }

    /// A host-name lookup never holds a call past the caller's own
    /// deadline, even when that comes before the wait ends (both
    /// reviewers' R2 Low).
    #[test]
    fn a_host_lookup_waits_no_longer_than_its_caller() {
        fn slow(_: &str) -> io::Result<Vec<SocketAddr>> {
            thread::sleep(Duration::from_millis(1500));
            Ok(vec![SocketAddr::from((Ipv4Addr::LOCALHOST, 8545))])
        }
        static CACHE: DnsCache = DnsCache::new(slow, Duration::from_secs(2));
        let start = Instant::now();
        let error = CACHE
            .resolve("node.example:443", Some(start + Duration::from_millis(200)))
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(
            start.elapsed() < Duration::from_millis(400),
            "{:?}",
            start.elapsed()
        );
    }

    /// Host names whose lookup hangs: the system lookup sleeps 5 s on them.
    pub(super) const HUNG: &str = "hung-resolver-";
    /// Every host name an agent resolved through [`BoundedDns`].
    pub(super) static RESOLVED: Mutex<Vec<String>> = Mutex::new(Vec::new());

    /// How often `name`'s netloc went through [`BoundedDns`].
    fn resolved(name: &str) -> usize {
        let netloc = format!("{HUNG}{name}.invalid:1");
        RESOLVED
            .lock()
            .unwrap()
            .iter()
            .filter(|resolved| **resolved == netloc)
            .count()
    }

    /// Astra R3 M1, Fable R3 L8: the primary's agents resolve through the
    /// bounded cache too. A hung resolver holds a canonical lookup, a polled
    /// call and the relay's fresh second try only for their bounds.
    #[test]
    fn a_hung_resolver_holds_no_primary_call_past_its_bound() {
        let hung = |name: &str| format!("http://{HUNG}{name}.invalid:1/");
        for (name, fallback) in [("canonical", None), ("canonical-f", Some(refused()))] {
            let start = Instant::now();
            let found = canonical_hash(
                &hung(name),
                fallback.as_deref(),
                7,
                start + Duration::from_millis(800),
            );
            assert_eq!(found, None, "{name}");
            assert!(
                start.elapsed() < Duration::from_millis(1300),
                "{name}: {:?}",
                start.elapsed()
            );
            assert!(resolved(name) >= 1, "{name}");
        }
        for (name, agent, bound) in [
            ("polled", agent(), DNS_WAIT),
            ("polled-primary", primary_agent(), PRIMARY_CALL_TIMEOUT),
        ] {
            let start = Instant::now();
            assert_eq!(
                rpc_result(&agent, &hung(name), "eth_blockNumber", json!([])),
                None
            );
            assert!(
                start.elapsed() < bound + Duration::from_millis(300),
                "{name}: {:?}",
                start.elapsed()
            );
            assert_eq!(resolved(name), 1, "{name}");
        }
        // The first try waits 500 ms, the fallback refuses at once, the
        // second try waits 2 s. A witness, so that the second try has more
        // than its 5 s connect left and takes its own kept agent.
        let relay = Relay::start(
            &hung("relay"),
            Some(&refused()),
            Instant::now() + Duration::from_secs(30),
        )
        .unwrap();
        let start = Instant::now();
        let reply = call(&relay, WITNESS);
        assert!(reply.starts_with("HTTP/1.1 502"), "{reply}");
        assert!(
            start.elapsed() < Duration::from_millis(3500),
            "{:?}",
            start.elapsed()
        );
        assert_eq!(resolved("relay"), 2);
    }

    /// Astra R2 M2: the start waits for the chain ids at most its wait,
    /// even when neither source answers (here both hang well past it).
    #[test]
    fn the_chain_check_at_start_is_bounded() {
        let hanging = || serving(Duration::from_secs(20), 200, r#"{"result":"0x1"}"#);
        let (primary, fallback) = (hanging(), hanging());
        let start = Instant::now();
        let checked = check_chains(
            (agent_within(Duration::from_secs(30)), &primary.url),
            (agent_within(Duration::from_secs(30)), &fallback.url),
            Duration::from_millis(500),
        );
        assert_eq!(checked, Ok(()));
        assert!(
            start.elapsed() < Duration::from_millis(900),
            "{:?}",
            start.elapsed()
        );
        primary.connections_from_test();
        fallback.connections_from_test();
    }

    /// A source on another chain is refused at start, without naming
    /// either URL; one that does not answer is not.
    #[test]
    fn a_fallback_on_another_chain_is_refused() {
        let chain = |id: &'static str| {
            serving(
                Duration::ZERO,
                200,
                format!(r#"{{"jsonrpc":"2.0","id":1,"result":"{id}"}}"#).leak(),
            )
        };
        for (primary, fallback, refusal) in [
            ("0x1", Some("0x1"), None),
            ("0x1", Some("0xaa36a7"), Some("chain 11155111, not mainnet")),
            ("0x5", Some("0x1"), Some("the primary RPC is on chain 5")),
            ("0x1", None, None),
            // Astra R2 Low: a primary known to be on another chain is
            // refused even when the fallback is silent.
            ("0x5", None, Some("the primary RPC is on chain 5")),
        ] {
            let primary = chain(primary);
            let fallback = fallback.map(chain);
            let fallback_url = fallback.as_ref().map_or_else(refused, |up| up.url.clone());
            let checked = check_fallback_chain(&primary.url, &fallback_url);
            match refusal {
                None => assert_eq!(checked, Ok(())),
                Some(reason) => {
                    let error = checked.unwrap_err();
                    assert!(error.contains(reason), "{error}");
                    assert!(!error.contains("127.0.0.1"), "{error}");
                }
            }
            primary.connections_from_test();
            if let Some(fallback) = fallback {
                fallback.connections_from_test();
            }
        }
    }

    #[test]
    fn only_a_read_call_closed_before_its_reply_is_resent() {
        use io::ErrorKind::*;
        let failed = |kind: io::ErrorKind| ureq::Error::from(io::Error::from(kind));
        for kind in [
            ConnectionAborted,
            ConnectionReset,
            BrokenPipe,
            UnexpectedEof,
        ] {
            assert_eq!(closed_before_reply(&failed(kind)), Some(kind));
        }
        for kind in [TimedOut, WouldBlock, InvalidInput, ConnectionRefused, Other] {
            assert_eq!(closed_before_reply(&failed(kind)), None, "{kind:?}");
        }
        let status = "HTTP/1.1 502 Bad Gateway\r\n\r\n".parse().unwrap();
        assert_eq!(closed_before_reply(&ureq::Error::Status(502, status)), None);

        let call = |method: &str| {
            json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": []}).to_string()
        };
        for method in READ_METHODS {
            assert!(is_read_call(call(method).as_bytes()), "{method}");
        }
        for body in [
            call("eth_sendRawTransaction"),
            call("eth_call"),
            format!("[{}]", call("eth_chainId")),
            r#"{"method":"eth_chainId","method":"eth_sendRawTransaction"}"#.into(),
            r#"{"method":"eth_sendRawTransaction","method":"eth_chainId"}"#.into(),
            r#"{"method":1}"#.into(),
            "{".into(),
        ] {
            assert!(!is_read_call(body.as_bytes()), "{body}");
        }
    }
}
