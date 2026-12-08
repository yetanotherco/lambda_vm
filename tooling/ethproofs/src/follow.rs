use std::io::ErrorKind;
use std::net::TcpStream;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tungstenite::{Error, Message};
use url::Url;

const POLL_INTERVAL: Duration = Duration::from_secs(1);
const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const WS_IO_TIMEOUT: Duration = Duration::from_secs(30);
const WS_PING: &[u8] = b"newHeads";

pub fn follow(
    http_url: &str,
    ws_url: Option<&str>,
    modulus: u64,
    prove: impl Fn(u64) -> Result<(), String> + Send + Sync + 'static,
) -> ! {
    let prove = Arc::new(prove);
    let mut latest = None;
    let mut active: Option<(u64, JoinHandle<()>)> = None;
    let mut on_head = |number: u64| {
        if latest.is_some_and(|last| number <= last) {
            return;
        }
        latest = Some(number);
        if !number.is_multiple_of(modulus) {
            return;
        }
        if let Some((block, worker)) = &active
            && !worker.is_finished()
        {
            eprintln!("Block {number} skipped: block {block} is still being processed");
            return;
        }
        eprintln!("Starting block {number}");
        let prove = Arc::clone(&prove);
        active = Some((
            number,
            thread::spawn(move || {
                if let Err(e) = prove(number) {
                    eprintln!("Block {number} failed: {e}");
                }
            }),
        ));
    };

    if let Some(url) = ws_url {
        eprintln!("Following newHeads over WebSocket (modulus {modulus})");
        loop {
            if let Err(error) = subscribe(url, &mut on_head) {
                eprintln!("{error}; reconnecting in 1 second");
            }
            thread::sleep(POLL_INTERVAL);
        }
    }

    eprintln!("Polling eth_blockNumber over HTTP (modulus {modulus})");
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(5))
        .build();
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": "eth_blockNumber", "params": []});
    loop {
        let start = Instant::now();
        let result = agent
            .post(http_url)
            .set("Content-Type", "application/json")
            .send_string(&request.to_string())
            .ok()
            .and_then(|response| serde_json::from_reader::<_, Value>(response.into_reader()).ok())
            .and_then(|response| block_number(&response["result"]));
        match result {
            Some(number) => on_head(number),
            None => eprintln!("eth_blockNumber request failed"),
        }
        thread::sleep(POLL_INTERVAL.saturating_sub(start.elapsed()));
    }
}

fn block_number(value: &Value) -> Option<u64> {
    u64::from_str_radix(value.as_str()?.strip_prefix("0x")?, 16).ok()
}

fn subscribe(url: &str, mut on_head: impl FnMut(u64)) -> Result<(), &'static str> {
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
                    && let Some(number) = block_number(&params["result"]["number"])
                {
                    on_head(number);
                }
            }
            Message::Ping(_) => socket.flush().map_err(|_| "WebSocket pong failed")?,
            Message::Pong(payload) if payload.as_ref() == WS_PING => ping_sent = None,
            Message::Close(_) => return Err("WebSocket closed"),
            _ => {}
        }
    }
}
