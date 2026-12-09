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

pub fn follow(
    http_url: &str,
    ws_url: Option<&str>,
    modulus: u64,
    mut enqueue: impl FnMut(Head) -> bool,
) -> Result<(), String> {
    let mut latest = None;
    let mut on_head = |head: Head| {
        let number = head.number;
        if latest.is_some_and(|(height, hash)| {
            number < height || (number == height && head.hash == hash)
        }) {
            return true;
        }
        latest = Some((number, head.hash));
        !number.is_multiple_of(modulus) || enqueue(head)
    };

    if let Some(url) = ws_url {
        eprintln!("Following newHeads over WebSocket (modulus {modulus})");
        loop {
            match subscribe(url, &mut on_head) {
                Ok(()) => return Err("fetcher stopped".into()),
                Err(error) => eprintln!("{error}; reconnecting in 1 second"),
            }
            thread::sleep(WS_RECONNECT_DELAY);
        }
    }

    eprintln!("Polling the block number over HTTP (modulus {modulus})");
    let agent = rpc::agent();
    let mut last_header = None;
    loop {
        let start = Instant::now();
        let height = rpc_result(&agent, http_url, "eth_blockNumber", json!([]))
            .and_then(|value| quantity(&value));
        match height {
            // While a selected height is the tip, its header is read again on
            // every poll, so a block replaced at that height is admitted
            // (`on_head` admits a new hash at the same height).
            Some(height) if last_header != Some(height) || height.is_multiple_of(modulus) => {
                let head =
                    rpc::header(&agent, http_url, height).and_then(|value| Head::read(&value));
                if let Some(head) = head {
                    last_header = Some(height);
                    if !on_head(head) {
                        return Err("fetcher stopped".into());
                    }
                } else {
                    eprintln!("eth_getBlockByNumber request failed for block {height}");
                }
            }
            Some(_) => {}
            None => eprintln!("eth_blockNumber request failed"),
        }
        thread::sleep(POLL_INTERVAL.saturating_sub(start.elapsed()));
    }
}

fn subscribe(url: &str, mut on_head: impl FnMut(Head) -> bool) -> Result<(), &'static str> {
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
    stream
        .set_read_timeout(Some(WS_IO_TIMEOUT))
        .map_err(|_| "cannot set WebSocket read timeout")?;
    stream
        .set_write_timeout(Some(WS_IO_TIMEOUT))
        .map_err(|_| "cannot set WebSocket write timeout")?;
    let (mut socket, _) =
        tungstenite::client_tls(url.as_str(), stream).map_err(|_| "WebSocket handshake failed")?;
    let request =
        json!({"jsonrpc": "2.0", "id": 1, "method": "eth_subscribe", "params": ["newHeads"]});
    socket
        .send(Message::text(request.to_string()))
        .map_err(|_| "WebSocket subscription request failed")?;

    let mut subscription = None;
    let mut ping_sent: Option<Instant> = None;
    loop {
        if ping_sent.is_some_and(|sent| sent.elapsed() >= WS_IO_TIMEOUT) {
            return Err("WebSocket pong timed out");
        }
        let message = match socket.read() {
            Ok(message) => message,
            Err(Error::Io(error))
                if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
            {
                if ping_sent.is_some() {
                    return Err("WebSocket pong timed out");
                }
                socket
                    .send(Message::Ping(WS_PING.into()))
                    .map_err(|_| "WebSocket ping failed")?;
                ping_sent = Some(Instant::now());
                continue;
            }
            Err(_) => return Err("WebSocket read failed"),
        };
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
                    && !on_head(head)
                {
                    return Ok(());
                }
            }
            Message::Ping(_) => socket.flush().map_err(|_| "WebSocket pong failed")?,
            Message::Pong(payload) if payload.as_ref() == WS_PING => ping_sent = None,
            Message::Close(_) => return Err("WebSocket closed"),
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
            let _ = follow(&url, ws.as_deref(), modulus, |head| {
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
}
