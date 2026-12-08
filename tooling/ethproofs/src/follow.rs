use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tungstenite::Message;

const POLL_INTERVAL: Duration = Duration::from_secs(1);

pub fn follow(
    http_url: &str,
    ws_url: Option<&str>,
    modulus: u64,
    prove: impl Fn(u64) -> Result<(), String> + Send + Sync + 'static,
) -> ! {
    let prove = Arc::new(prove);
    let mut latest = None;
    let mut active: Option<(u64, JoinHandle<()>)> = None;
    let mut on_head = |number| {
        if latest.is_some_and(|last| number <= last) {
            return;
        }
        latest = Some(number);
        if number % modulus != 0 {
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
        active = Some((number, thread::spawn(move || {
            if let Err(e) = prove(number) {
                eprintln!("Block {number} failed: {e}");
            }
        })));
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
    let (mut socket, _) = tungstenite::connect(url).map_err(|_| "WebSocket connection failed")?;
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": "eth_subscribe", "params": ["newHeads"]});
    socket
        .send(Message::text(request.to_string()))
        .map_err(|_| "WebSocket subscription request failed")?;

    let mut subscription = None;
    loop {
        match socket.read().map_err(|_| "WebSocket read failed")? {
            Message::Text(text) => {
                let Ok(message) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                if message["id"] == 1 {
                    subscription = Some(
                        message["result"].as_str()
                            .ok_or("newHeads subscription refused")?.to_owned(),
                    );
                }
                let params = &message["params"];
                if message["method"] == "eth_subscription"
                    && subscription.as_deref().is_some_and(|id| params["subscription"] == id)
                    && let Some(number) = block_number(&params["result"]["number"])
                {
                    on_head(number);
                }
            }
            Message::Ping(_) => socket.flush().map_err(|_| "WebSocket pong failed")?,
            Message::Close(_) => return Err("WebSocket closed"),
            _ => {}
        }
    }
}
