use std::time::Duration;

use serde_json::{Value, json};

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
