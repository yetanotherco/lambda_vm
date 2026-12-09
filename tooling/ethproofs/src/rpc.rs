use std::io::Read;
use std::net::Ipv4Addr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::parse::{BlockHash, block_hash};

pub fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .redirects(0)
        .timeout(Duration::from_secs(5))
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

pub fn canonical_hash(url: &str, number: u64) -> Option<BlockHash> {
    block_hash(header(&agent(), url, number)?["hash"].as_str()?)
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

const RELAY_WORKERS: usize = 4;
const RELAY_POLL: Duration = Duration::from_millis(50);
const RELAY_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const MAX_RPC_REQUEST_BYTES: u64 = 16 << 20;

/// Serve replay's JSON-RPC requests on loopback while `replay` runs. Each
/// forwarded request may run until the calling stage's `deadline`, so the
/// relay never cuts a request the stage still waits for. The forwarders are
/// detached: returning never waits for a hung upstream, and a forwarder still
/// in flight ends by the deadline.
pub(crate) fn with_relay<T>(
    upstream: &str,
    deadline: Instant,
    replay: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, String> {
    let server = Arc::new(
        Server::http((Ipv4Addr::LOCALHOST, 0))
            .map_err(|e| format!("cannot start the RPC relay: {e}"))?,
    );
    let local_url = format!("http://{}", server.server_addr());
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(RELAY_CONNECT_TIMEOUT)
        .build();

    struct Stop(Arc<AtomicBool>);
    impl Drop for Stop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let stop = Stop(Arc::new(AtomicBool::new(false)));
    for _ in 0..RELAY_WORKERS {
        let (server, agent, stop) = (Arc::clone(&server), agent.clone(), Arc::clone(&stop.0));
        let upstream = upstream.to_owned();
        thread::Builder::new()
            .name("rpc-relay".into())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    match server.recv_timeout(RELAY_POLL) {
                        Ok(Some(request)) => forward(request, &agent, &upstream, deadline),
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            })
            .map_err(|e| format!("cannot start the RPC relay: {e}"))?;
    }
    replay(&local_url)
}

fn forward(mut request: Request, agent: &ureq::Agent, upstream: &str, deadline: Instant) {
    if request.method() != &Method::Post || request.url() != "/" {
        let _ = request.respond(Response::empty(404));
        return;
    }

    let mut body = Vec::new();
    if request
        .as_reader()
        .take(MAX_RPC_REQUEST_BYTES + 1)
        .read_to_end(&mut body)
        .is_err()
    {
        let _ = request.respond(Response::empty(400));
        return;
    }
    if body.len() as u64 > MAX_RPC_REQUEST_BYTES {
        let _ = request.respond(Response::empty(413));
        return;
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        let _ = request.respond(Response::empty(504));
        return;
    }
    // ureq's request timeout also bounds reading the reply's body.
    let response = agent
        .post(upstream)
        .timeout(remaining)
        .set("Content-Type", "application/json")
        .send_bytes(&body);
    match response {
        Ok(reply) if (200..300).contains(&reply.status()) => {
            let response = Response::new(
                StatusCode(reply.status()),
                vec![Header::from_bytes("Content-Type", "application/json").unwrap()],
                reply.into_reader(),
                None,
                None,
            );
            let _ = request.respond(response);
        }
        Ok(_) | Err(ureq::Error::Transport(_)) => {
            let _ = request.respond(Response::empty(502));
        }
        Err(ureq::Error::Status(status, _)) => {
            let _ = request.respond(Response::empty(status));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Invariant 3: teardown never waits for a hung upstream once replay
    /// has returned.
    #[test]
    fn relay_teardown_does_not_wait_for_a_hung_upstream() {
        let upstream = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let url = format!("http://{}/", upstream.local_addr().unwrap());
        let (accepted, connected) = std::sync::mpsc::channel();
        let holder = thread::spawn(move || {
            let (connection, _) = upstream.accept().unwrap();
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
}
