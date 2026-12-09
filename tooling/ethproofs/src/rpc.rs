use std::io::Read;
use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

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
const MAX_RPC_REQUEST_BYTES: u64 = 16 << 20;

/// Serve replay's JSON-RPC requests on loopback for the lifetime of the child.
pub(crate) fn with_relay<T>(
    upstream: &str,
    replay: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, String> {
    let server = Server::http((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| format!("cannot start the RPC relay: {e}"))?;
    let local_url = format!("http://{}", server.server_addr());
    let agent = ureq::AgentBuilder::new()
        .redirects(0)
        .timeout_connect(Duration::from_secs(5))
        .timeout(Duration::from_secs(30))
        .build();

    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    let stop = AtomicBool::new(false);
    thread::scope(|scope| {
        for _ in 0..RELAY_WORKERS {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    match server.recv_timeout(RELAY_POLL) {
                        Ok(Some(request)) => forward(request, &agent, upstream),
                        Ok(None) => {}
                        Err(_) => break,
                    }
                }
            });
        }
        let _stop = Stop(&stop);
        replay(&local_url)
    })
}

fn forward(mut request: Request, agent: &ureq::Agent, upstream: &str) {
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

    let response = agent
        .post(upstream)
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

        with_relay(&url, |local_url| {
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
        })
        .unwrap();
        worker.join().unwrap();
    }
}
