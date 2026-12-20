//! The client against a local mock of the EthProofs API (127.0.0.1 only) and
//! fake tools (shell scripts standing in for `cli` and the converter). No test
//! reaches any external service.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

use base64::Engine;
use ethproofs_client::client::{Attempt, DryRun, Http, PostOutcome, Sink, url_may_carry_key};
use ethproofs_client::payload::{BlockRef, CreateCluster, DeploymentType, Proved, verifier_id};
use ethproofs_client::pipeline::{
    BlockJob, Follower, PUBLISHERS, Timeline, Tools, Verifier, Witness, run_block, start_follower,
};
use ethproofs_client::resident::ResidentProver;
use serde_json::{Value, json};

#[derive(Clone, Debug)]
struct Request {
    method: String,
    path: String,
    authorization: Option<String>,
    body: Value,
}

/// Serves one scripted `(status, body)` reply a connection, records each
/// request, and stops after the script.
struct Mock {
    url: String,
    seen: Arc<Mutex<Vec<Request>>>,
    handle: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(replies: Vec<(u16, &'static str)>) -> Self {
        Self::start_observing(replies, |_| {})
    }

    fn start_observing(
        replies: Vec<(u16, &'static str)>,
        observe: impl Fn(&str) + Send + 'static,
    ) -> Self {
        Self::start_after_drops(0, replies, observe)
    }

    /// Closes the first `drops` connections before any response, then
    /// serves `replies`.
    fn start_after_drops(
        drops: usize,
        replies: Vec<(u16, &'static str)>,
        observe: impl Fn(&str) + Send + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/api/v0", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&seen);
        let handle = std::thread::spawn(move || {
            for _ in 0..drops {
                drop(listener.accept().unwrap());
            }
            for (status, reply) in replies {
                let (stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let mut parts = line.split_whitespace();
                let method = parts.next().unwrap_or("").to_owned();
                let path = parts.next().unwrap_or("").to_owned();
                let mut length = 0usize;
                let mut authorization = None;
                loop {
                    let mut header = String::new();
                    reader.read_line(&mut header).unwrap();
                    let header = header.trim_end();
                    if header.is_empty() {
                        break;
                    }
                    let (name, value) = header.split_once(':').unwrap();
                    match name.to_ascii_lowercase().as_str() {
                        "content-length" => length = value.trim().parse().unwrap(),
                        "authorization" => authorization = Some(value.trim().to_owned()),
                        _ => {}
                    }
                }
                let mut body = vec![0u8; length];
                reader.read_exact(&mut body).unwrap();
                observe(&path);
                record.lock().unwrap().push(Request {
                    method,
                    path,
                    authorization,
                    body: serde_json::from_slice(&body).unwrap_or(Value::Null),
                });
                let mut stream = stream;
                let headers = match status {
                    307 => "Location: /redirect\r\n",
                    429 => "Retry-After: 1\r\n",
                    _ => "",
                };
                write!(
                    stream,
                    "HTTP/1.1 {status} X\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
                stream.flush().unwrap();
            }
        });
        Self {
            url,
            seen,
            handle: Some(handle),
        }
    }

    fn requests(mut self) -> Vec<Request> {
        self.handle.take().unwrap().join().unwrap();
        self.seen.lock().unwrap().clone()
    }
}

fn http(url: &str) -> Http {
    Http::new(url, "test-key".into())
        .unwrap()
        .with_retries(3, Duration::from_millis(1))
}

#[test]
fn stage_bodies_match_the_api_schema() {
    let block = BlockRef {
        block_number: 25368400,
        cluster_id: 3,
    };
    assert_eq!(
        serde_json::to_value(&block).unwrap(),
        json!({"block_number": 25368400, "cluster_id": 3})
    );
    let proved = Proved::new(block.clone(), 8912, Some(20296269), b"proof", "vid".into()).unwrap();
    assert_eq!(
        serde_json::to_value(&proved).unwrap(),
        json!({
            "block_number": 25368400,
            "cluster_id": 3,
            "proving_time": 8912,
            "proving_cycles": 20296269,
            "proof": "cHJvb2Y=",
            "verifier_id": "vid",
        })
    );
    // Cycles are optional in the API: omitted, not null.
    let no_cycles = Proved::new(block.clone(), 1, None, b"p", "v".into()).unwrap();
    assert!(
        serde_json::to_value(&no_cycles)
            .unwrap()
            .get("proving_cycles")
            .is_none()
    );
    // The API refuses these; refuse them before sending.
    assert!(Proved::new(block.clone(), 0, None, b"p", "v".into()).is_err());
    assert!(Proved::new(block.clone(), 1, Some(0), b"p", "v".into()).is_err());
    assert!(Proved::new(block, 1, None, b"", "v".into()).is_err());
}

#[test]
fn cluster_body_matches_the_api_schema() {
    let body = CreateCluster {
        name: "lambda-vm-1x5090".into(),
        zkvm_version_id: 7,
        num_gpus: 1,
        hardware_description: Some("1x RTX 5090, 16-core CPU".into()),
        deployment_type: DeploymentType::OnPrem,
    };
    body.validate().unwrap();
    assert_eq!(
        serde_json::to_value(&body).unwrap(),
        json!({
            "name": "lambda-vm-1x5090",
            "zkvm_version_id": 7,
            "num_gpus": 1,
            "hardware_description": "1x RTX 5090, 16-core CPU",
            "deployment_type": "on-prem",
        })
    );
    let long = CreateCluster {
        name: "x".repeat(51),
        ..body.clone()
    };
    assert!(long.validate().is_err());
    let zero = CreateCluster {
        num_gpus: 0,
        ..body
    };
    assert!(zero.validate().is_err());
}

#[test]
fn verifier_id_names_the_elf_and_the_profile() {
    let a = verifier_id(b"elf-a", 2);
    assert!(a.starts_with("lambda-vm:elf-blake3:"));
    assert!(a.ends_with(":c2"));
    assert_ne!(a, verifier_id(b"elf-b", 2));
    assert_ne!(a, verifier_id(b"elf-a", 1));
}

#[test]
fn http_posts_with_the_bearer_key_and_reads_the_proof_id() {
    let mock = Mock::start(vec![(200, r#"{"proof_id": 42}"#)]);
    let mut client = http(&mock.url);
    let body = json!({"block_number": 100, "cluster_id": 1});
    let outcome = client.post("/proofs/queued", &body).unwrap();
    assert_eq!(outcome, PostOutcome::Accepted { proof_id: Some(42) });
    let seen = mock.requests();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].method, "POST");
    assert_eq!(seen[0].path, "/api/v0/proofs/queued");
    assert_eq!(seen[0].authorization.as_deref(), Some("Bearer test-key"));
    assert_eq!(seen[0].body, body);
}

#[test]
fn http_retries_a_server_error_then_succeeds() {
    let mock = Mock::start(vec![
        (500, "oops"),
        (502, "oops"),
        (200, r#"{"proof_id": 1}"#),
    ]);
    let mut client = http(&mock.url);
    let outcome = client.post("/proofs/proving", &json!({})).unwrap();
    assert_eq!(outcome, PostOutcome::Accepted { proof_id: Some(1) });
    assert_eq!(mock.requests().len(), 3);
}

#[test]
fn http_retries_rate_limiting_after_the_requested_delay() {
    let mock = Mock::start(vec![(429, "Rate limited"), (200, "{}")]);
    let mut client = http(&mock.url);
    let start = std::time::Instant::now();
    assert_eq!(
        client.post("/proofs/queued", &json!({})).unwrap(),
        PostOutcome::Accepted { proof_id: None }
    );
    assert!(start.elapsed() >= Duration::from_secs(1));
    assert_eq!(mock.requests().len(), 2);
}

#[test]
fn http_does_not_retry_a_client_error() {
    let mock = Mock::start(vec![(401, "Invalid API key")]);
    let mut client = http(&mock.url);
    let err = client.post("/proofs/queued", &json!({})).unwrap_err();
    assert!(err.contains("HTTP 401"), "{err}");
    assert!(err.contains("Invalid API key"), "{err}");
    assert_eq!(mock.requests().len(), 1);
}

/// Astra 10: a refusal's body reaches the log bounded, printable and
/// without the API key.
#[test]
fn http_logs_a_refusal_body_bounded_and_masked() {
    const BODY: &str = "{\"error\": \"bad token test-key\"}\u{1b}[31m\r\nX-Trace: 0123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789012345678901234567890123456789 tail";
    let mock = Mock::start(vec![(403, BODY)]);
    let err = http(&mock.url)
        .post("/proofs/queued", &json!({}))
        .unwrap_err();
    assert!(
        err.starts_with("POST /proofs/queued: HTTP 403: {\"error\": \"bad token <redacted>\"}"),
        "{err}"
    );
    assert!(!err.contains("test-key"), "{err}");
    assert!(!err.contains("tail"), "{err}");
    assert!(
        err.chars().all(|c| c.is_ascii_graphic() || c == ' '),
        "{err:?}"
    );
    assert!(err.ends_with("..."), "{err}");
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn http_reads_409_as_already_proved() {
    let mock = Mock::start(vec![(409, "Proof already proved")]);
    let mut client = http(&mock.url);
    let outcome = client.post("/proofs/proved", &json!({})).unwrap();
    assert_eq!(outcome, PostOutcome::AlreadyProved);
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn http_refuses_redirects() {
    let mock = Mock::start(vec![(307, "")]);
    let error = http(&mock.url)
        .post("/proofs/queued", &json!({}))
        .unwrap_err();
    assert!(error.contains("HTTP 307"), "{error}");
    assert_eq!(mock.requests().len(), 1);
}

#[test]
fn http_gives_up_after_its_attempts() {
    let mock = Mock::start(vec![(503, ""), (503, ""), (503, "")]);
    let mut client = http(&mock.url);
    let err = client.post("/proofs/queued", &json!({})).unwrap_err();
    assert!(err.contains("after 3 attempts"), "{err}");
    assert_eq!(mock.requests().len(), 3);
}

#[test]
fn the_key_only_goes_over_https_or_to_this_machine() {
    assert!(url_may_carry_key("https://example.invalid/api/v0"));
    assert!(url_may_carry_key("http://127.0.0.1:8080/api/v0"));
    assert!(url_may_carry_key("http://localhost/api/v0"));
    assert!(url_may_carry_key("http://[::1]:9/api/v0"));
    assert!(!url_may_carry_key("http://example.invalid/api/v0"));
    assert!(!url_may_carry_key(
        "http://127.0.0.1.example.invalid/api/v0"
    ));
    assert!(!url_may_carry_key("ftp://127.0.0.1/"));
    for url in [
        "https://example.invalid/api/v0?",
        "https://example.invalid/api/v0#",
        "https://user:secret@example.invalid/api/v0",
        "https://@example.invalid/api/v0",
    ] {
        assert!(!url_may_carry_key(url));
    }
    assert!(Http::new("http://example.invalid/api/v0", "k".into()).is_err());
    assert!(Http::new("https://example.invalid/api/v0", " ".into()).is_err());
    let debug = format!(
        "{:?}",
        Http::new("https://example.invalid", "secret".into()).unwrap()
    );
    assert!(!debug.contains("secret"), "{debug}");
}

#[test]
fn dry_run_prints_and_sends_nothing() {
    let mut out = Vec::new();
    let mut sink = DryRun::new(&mut out);
    let body = json!({"block_number": 100, "cluster_id": 1, "proof": "QUJD"});
    assert_eq!(
        sink.post("/proofs/proved", &body).unwrap(),
        PostOutcome::DryRun
    );
    let text = String::from_utf8(out).unwrap();
    assert!(text.starts_with("DRY RUN POST /proofs/proved "), "{text}");
    // The proof is summarised, not printed.
    assert!(!text.contains("QUJD"), "{text}");
    assert!(text.contains("<base64, 4 chars"), "{text}");
}

// ---- The whole block against fake tools ----

const BLOCK: u64 = 25368400;
const HASH: [u8; 32] = [0x11; 32];
const HEADER: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"number":"0x1831750","hash":"0x1111111111111111111111111111111111111111111111111111111111111111"}}"#;
/// Block N + 1, built on [`HEADER`].
const CHILD_HEADER: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"number":"0x1831751","hash":"0x3333333333333333333333333333333333333333333333333333333333333333","parentHash":"0x1111111111111111111111111111111111111111111111111111111111111111"}}"#;
const REORG_HEADER: &str = r#"{"jsonrpc":"2.0","id":1,"result":{"number":"0x1831750","hash":"0x2222222222222222222222222222222222222222222222222222222222222222"}}"#;

fn proof() -> Vec<u8> {
    proof_of_hash(HASH)
}

fn proof_of_hash(hash: [u8; 32]) -> Vec<u8> {
    // Version 5 under profile 2, the jobs' compression.
    let mut proof = b"LVBLOCK3\x05\x02".to_vec();
    proof.extend([0; 25]); // No table variables or ranges, followed by 23 counts.
    proof.extend([0xc0, 0x01]); // 192-byte GP2 public output.
    proof.extend([0; 64]);
    proof.extend(hash);
    proof.extend([0; 96]);
    proof
}

fn script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, format!("#!/bin/sh\nset -e\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// A converter that writes an input naming `block`, and a `cli` whose
/// `verify` exits with `verify_exit`.
fn fake_tools(dir: &Path, block: u64, network: &str, verify_exit: u8) -> Tools {
    let fixture = dir.join("proof-fixture.bin");
    std::fs::write(&fixture, proof()).unwrap();
    let hash = "11".repeat(32);
    let converter = script(
        dir,
        "converter",
        &format!(
            "printf input > \"$2\"\necho \"block {block} with 3 transactions\"\necho \"block hash {hash} state root 00\"\necho \"wrote $2 (5 bytes): 1 block(s) from {network} starting at #{block}, 3 transaction(s), 63000 gas, with 0 pairing records from 0 calls\""
        ),
    );
    let cli = script(
        dir,
        "cli",
        &format!(
            r#"case "$1" in
  prove) out=""; while [ $# -gt 0 ]; do [ "$1" = "--output" ] && out="$2"; shift; done
         cp '{fixture}' "$out"; echo "Output: 00"; echo "Proving time: 1.234s (the levels driver's clock)"; echo "Cycles: 4242";;
  verifier-key) [ "$3" = "-o" ]; printf key > "$4";;
  verify) [ "$6" = "--chain-config-hash" ]
          [ "$7" = "0xde8054a5fce1e2450db9591cf7e54c07a77200849e014bc211d67def16f26586" ]
          [ "$8" = "--verifier-key" ]; [ -s "$9" ]
          exit {verify_exit};;
  *) exit 64;;
esac"#,
            fixture = fixture.display()
        ),
    );
    Tools {
        cli,
        converter,
        replay: None,
    }
}

fn job(dir: &Path) -> BlockJob {
    let elf = dir.join("ethrex.elf");
    std::fs::write(&elf, b"\x7fELF fake").unwrap();
    let cache = dir.join("cache.json");
    std::fs::write(&cache, b"{}").unwrap();
    BlockJob {
        block_number: BLOCK,
        head_hash: None,
        cluster_id: 9,
        elf,
        witness: Witness::Cache(cache),
        work_dir: dir.join("work"),
        compression: 2,
        prove_timeout: Duration::from_secs(600),
    }
}

/// Fetches `job`'s witness through a fake replay and an RPC mock that
/// answers the canonical-hash reads with `replies`: a submitted proof needs
/// the chain.
fn from_rpc(
    dir: &Path,
    tools: &mut Tools,
    job: &mut BlockJob,
    replies: Vec<(u16, &'static str)>,
) -> Mock {
    tools.replay = Some(script(
        dir,
        "replay",
        &format!("printf '{{}}' > \"$7/cache_mainnet_{BLOCK}.json\""),
    ));
    let rpc = Mock::start(replies);
    job.witness = Witness::Rpc {
        url: rpc.url.clone(),
        fallback: None,
        network: "mainnet".into(),
    };
    rpc
}

#[test]
fn a_block_posts_queued_proving_proved_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let mut job = job(dir.path());
    // The selected head, then the proved send's check.
    let rpc = from_rpc(dir.path(), &mut tools, &mut job, vec![(200, HEADER); 2]);
    let mock = Mock::start(vec![
        (200, r#"{"proof_id": 5}"#),
        (200, r#"{"proof_id": 5}"#),
        (200, r#"{"proof_id": 5}"#),
    ]);
    let mut client = http(&mock.url);
    let mut log = Vec::new();
    let report = run_block(&job, &tools, &mut client, &mut log)
        .unwrap()
        .unwrap();
    let seen = mock.requests();
    let paths: Vec<_> = seen.iter().map(|r| r.path.as_str()).collect();
    assert_eq!(
        paths,
        [
            "/api/v0/proofs/queued",
            "/api/v0/proofs/proving",
            "/api/v0/proofs/proved"
        ]
    );
    let block = json!({"block_number": BLOCK, "cluster_id": 9});
    assert_eq!(seen[0].body, block);
    assert_eq!(seen[1].body, block);
    let proved = &seen[2].body;
    assert_eq!(proved["block_number"], BLOCK);
    assert_eq!(proved["cluster_id"], 9);
    assert_eq!(proved["proving_time"], 1234);
    assert_eq!(proved["proving_cycles"], 4242);
    assert_eq!(
        base64::engine::general_purpose::STANDARD
            .decode(proved["proof"].as_str().unwrap())
            .unwrap(),
        proof()
    );
    assert_eq!(
        proved["verifier_id"],
        verifier_id(b"\x7fELF fake", 2).as_str()
    );
    assert_eq!(report.proving_time_ms, 1234);
    assert_eq!(report.cycles, Some(4242));
    assert_eq!(report.proof_bytes, proof().len());
    // The full proved body is kept on disk, byte for byte what was posted.
    let kept: Value =
        serde_json::from_slice(&std::fs::read(&report.proved_body_path).unwrap()).unwrap();
    assert_eq!(&kept, proved);
    assert_eq!(rpc.requests().len(), 2);
}

/// Astra R3-3: the library refuses to submit a proof of a cached witness,
/// as the command line does; a dry run still proves it.
#[test]
fn a_cached_witness_is_never_submitted() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let job = job(dir.path());
    let mock = Mock::start(vec![]);
    let error = run_block(&job, &tools, &mut http(&mock.url), &mut Vec::new()).unwrap_err();
    assert!(
        error.contains("a cached witness is never submitted"),
        "{error}"
    );
    assert!(mock.requests().is_empty());
    assert!(!job.work_dir.exists());

    // The follower's publisher refuses it too.
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let live = Gated {
        dry_run: false,
        ..gated(&posts, &open, PostOutcome::DryRun)
    };
    let sink = || gated(&posts, &open, PostOutcome::DryRun);
    let follower = start(dir.path(), tools, [sink(), sink(), live]);
    let job = follower_job(dir.path(), BLOCK, false);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    let error = follower.shutdown().unwrap_err();
    assert!(
        error.contains("a cached witness is never submitted"),
        "{error}"
    );
    assert!(proof_of(dir.path(), BLOCK).exists());
    assert!(posts.of("/proofs/proved").is_empty());
}

#[test]
fn an_already_proved_block_is_skipped() {
    for (replies, last_path) in [
        (vec![(409, "")], "/api/v0/proofs/queued"),
        (vec![(200, "{}"), (409, "")], "/api/v0/proofs/proving"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
        let mut job = job(dir.path());
        if last_path == "/api/v0/proofs/queued" {
            // There is no replay binary. Reaching the fetch stage would fail.
            job.head_hash = Some(HASH);
            job.witness = Witness::Rpc {
                url: "http://127.0.0.1:1".into(),
                fallback: None,
                network: "mainnet".into(),
            };
        } else {
            job.head_hash = Some(HASH);
            from_rpc(dir.path(), &mut tools, &mut job, vec![]);
        }
        let mock = Mock::start(replies);
        let mut client = http(&mock.url);
        let mut log = Vec::new();
        assert!(
            run_block(&job, &tools, &mut client, &mut log)
                .unwrap()
                .is_none()
        );
        assert!(
            String::from_utf8(log)
                .unwrap()
                .contains("skipped: already proved")
        );
        assert_eq!(mock.requests().last().unwrap().path, last_path);
        assert!(!job.work_dir.join(format!("proof_{BLOCK}.bin")).exists());
    }
}

fn wait_for(path: &Path) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !path.exists() {
        assert!(Instant::now() < deadline, "waiting for {}", path.display());
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn the_follower_overlaps_status_posts_with_work() {
    let dir = tempfile::tempdir().unwrap();
    let job = job(dir.path());
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    tools.replay = Some(script(
        dir.path(),
        "replay",
        &format!("printf '{{}}' > \"$7/cache_mainnet_{BLOCK}.json\""),
    ));
    let rpc = Mock::start(vec![(200, HEADER)]);
    let job = BlockJob {
        head_hash: Some(HASH),
        witness: Witness::Rpc {
            url: rpc.url.clone(),
            fallback: None,
            network: "mainnet".into(),
        },
        ..job
    };
    let verifier = Verifier::build(&tools, &job.elf, dir.path(), job.compression).unwrap();
    let work = job.work_dir.clone();
    let location = work.clone();
    let mock =
        Mock::start_observing(
            vec![(200, "{}"), (200, "{}"), (200, "{}")],
            move |path| match path {
                "/api/v0/proofs/queued" => {
                    wait_for(&location.join(format!("input_{BLOCK}.bin")));
                }
                "/api/v0/proofs/proving" => wait_for(&location.join(format!("prove_{BLOCK}.log"))),
                "/api/v0/proofs/proved" => {
                    assert!(!location.join(format!("verify_{BLOCK}.log")).exists());
                }
                _ => panic!("unexpected request {path}"),
            },
        );
    let follower = start_follower(
        tools,
        None,
        verifier,
        Box::new(http(&mock.url)),
        Box::new(http(&mock.url)),
        vec![Box::new(http(&mock.url))],
    );
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert!(work.join(format!("prove_{BLOCK}.log")).exists());
    assert!(work.join(format!("verify_{BLOCK}.log")).exists());
    let paths: Vec<_> = mock.requests().into_iter().map(|r| r.path).collect();
    assert_eq!(
        paths,
        [
            "/api/v0/proofs/queued",
            "/api/v0/proofs/proving",
            "/api/v0/proofs/proved"
        ]
    );
    assert_eq!(rpc.requests()[0].body["method"], "eth_getBlockByNumber");
}

/// Status posts recorded as `(path, block)` when they start. A closed gate
/// holds every post until it opens.
#[derive(Clone, Default)]
struct Posts(Arc<Mutex<Vec<(String, u64)>>>);

impl Posts {
    fn of(&self, path: &str) -> Vec<u64> {
        let posts = self.0.lock().unwrap();
        posts
            .iter()
            .filter(|(seen, _)| seen == path)
            .map(|(_, block)| *block)
            .collect()
    }
}

struct Gated {
    posts: Posts,
    open: Arc<AtomicBool>,
    outcome: PostOutcome,
    dry_run: bool,
}

impl Sink for Gated {
    fn dry_run(&self) -> bool {
        self.dry_run
    }

    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        let block = body["block_number"].as_u64().unwrap();
        self.posts.0.lock().unwrap().push((path.to_owned(), block));
        let deadline = Instant::now() + Duration::from_secs(30);
        while !self.open.load(Ordering::SeqCst) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(self.outcome.clone())
    }
}

/// Fake tools for the follower. The cache file names the block, its speed
/// and its hash byte (0x11 by default); the converter passes the hash byte
/// on as the input, and `cli prove` marks its start, waits for `release`,
/// then writes a proof of that hash. The replay writes the hash bytes listed
/// in `hashes`, one a fetch.
fn follower_tools(dir: &Path) -> (Tools, PathBuf) {
    std::fs::write(dir.join("ethrex.elf"), b"\x7fELF fake").unwrap();
    for byte in [0x11, 0x22] {
        let fixture = dir.join(format!("proof-{byte:02x}.bin"));
        std::fs::write(fixture, proof_of_hash([byte; 32])).unwrap();
    }
    let release = dir.join("release");
    let converter = script(
        dir,
        "converter",
        r#"n=$(sed -n 1p "$1")
if [ "$(sed -n 2p "$1")" = slow ]; then sleep 1; fi
h=$(sed -n 3p "$1"); [ -n "$h" ] || h=11
printf '%s' "$h" > "$2"
hash=""; i=0; while [ $i -lt 32 ]; do hash="$hash$h"; i=$((i + 1)); done
echo "block hash $hash state root 00"
echo "wrote $2 (2 bytes): 1 block(s) from mainnet starting at #$n, 3 transaction(s), 63000 gas""#,
    );
    let cli = script(
        dir,
        "cli",
        &format!(
            r#"case "$1" in
  prove) in=""; out=""
         while [ $# -gt 0 ]; do
           [ "$1" = "--input" ] && in="$2"; [ "$1" = "--output" ] && out="$2"; shift
         done
         : > "$out.started"
         i=0; while [ ! -e '{release}' ]; do i=$((i + 1)); [ $i -lt 600 ]; sleep 0.05; done
         cp "{dir}/proof-$(cat "$in").bin" "$out"; echo "Proving time: 1.234s"; echo "Cycles: 4242";;
  verifier-key) printf key > "$4";;
  verify) ;;
  *) exit 64;;
esac"#,
            release = release.display(),
            dir = dir.display()
        ),
    );
    let replay = script(
        dir,
        "replay",
        &format!(
            r#"k=$(cat '{dir}/fetches' 2>/dev/null || echo 0); k=$((k + 1)); echo "$k" > '{dir}/fetches'
printf '%s\nfast\n%s\n' "$2" "$(sed -n "${{k}}p" '{dir}/hashes')" > "$7/cache_mainnet_$2.json""#,
            dir = dir.display()
        ),
    );
    let tools = Tools {
        cli,
        converter,
        replay: Some(replay),
    };
    (tools, release)
}

fn follower_job(dir: &Path, block: u64, slow: bool) -> BlockJob {
    let cache = dir.join(format!("cache-{block}.json"));
    let speed = if slow { "slow" } else { "fast" };
    std::fs::write(&cache, format!("{block}\n{speed}\n")).unwrap();
    BlockJob {
        block_number: block,
        head_hash: Some(HASH),
        cluster_id: 9,
        elf: dir.join("ethrex.elf"),
        witness: Witness::Cache(cache),
        work_dir: dir.join(format!("block-{block}")),
        compression: 2,
        prove_timeout: Duration::from_secs(60),
    }
}

fn proof_of(dir: &Path, block: u64) -> PathBuf {
    dir.join(format!("block-{block}/proof_{block}.bin"))
}

fn start(dir: &Path, tools: Tools, sinks: [Gated; 3]) -> ethproofs_client::pipeline::Follower {
    let verifier = Verifier::build(&tools, &dir.join("ethrex.elf"), dir, 2).unwrap();
    let [queued, proving, proved] = sinks;
    start_follower(
        tools,
        None,
        verifier,
        Box::new(queued),
        Box::new(proving),
        vec![Box::new(proved)],
    )
}

fn gated(posts: &Posts, open: &Arc<AtomicBool>, outcome: PostOutcome) -> Gated {
    Gated {
        posts: posts.clone(),
        open: Arc::clone(open),
        outcome,
        dry_run: true,
    }
}

/// A follower job fetched through `rpc`, selected at head hash `head`.
fn rpc_job(dir: &Path, rpc: &Mock, head: u8) -> BlockJob {
    BlockJob {
        head_hash: Some([head; 32]),
        witness: Witness::Rpc {
            url: rpc.url.clone(),
            fallback: None,
            network: "mainnet".into(),
        },
        ..follower_job(dir, BLOCK, false)
    }
}

/// N-M2: a witness holding the block that replaced the selected head is
/// proved once the chain confirms it is canonical.
#[test]
fn the_canonical_replacement_of_a_selected_head_is_proved() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    std::fs::write(dir.path().join("hashes"), "11\n").unwrap();
    // The fetcher's canonical lookup, then the proved post's check.
    let rpc = Mock::start(vec![(200, HEADER), (200, HEADER)]);
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let sink = || gated(&posts, &open, PostOutcome::DryRun);
    let follower = start(dir.path(), tools, [sink(), sink(), sink()]);
    let job = rpc_job(dir.path(), &rpc, 0x22);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert_eq!(posts.of("/proofs/proved"), [BLOCK]);
    assert_eq!(rpc.requests().len(), 2);
}

/// Astra R2 H1: adopting a replacement block as the head asks the primary
/// only. The primary closes two lookups before any response, then names the
/// selected head; a fallback naming the witness's block is never asked, so
/// the witness is refused and nothing is posted.
#[test]
fn a_replacement_block_is_adopted_on_the_primary_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    std::fs::write(dir.path().join("hashes"), "11\n").unwrap();
    let rpc = Mock::start_after_drops(2, vec![(200, REORG_HEADER)], |_| {});
    let fallback = Mock::start(vec![(200, HEADER), (200, HEADER)]);
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let sink = || gated(&posts, &open, PostOutcome::DryRun);
    let follower = start(dir.path(), tools, [sink(), sink(), sink()]);
    let mut job = rpc_job(dir.path(), &rpc, 0x22);
    if let Witness::Rpc { fallback: f, .. } = &mut job.witness {
        *f = Some(fallback.url.clone());
    }
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    let failed = follower.shutdown().unwrap_err();
    assert!(failed.contains("not the selected head"), "{failed}");
    assert!(posts.of("/proofs/proved").is_empty());
    assert!(fallback.seen.lock().unwrap().is_empty());
    assert_eq!(rpc.requests().len(), 1);
}

/// Astra R3-4: a finished proof whose block was replaced is not published,
/// and the canonical block at that height is not re-admitted: the next
/// selected head is proved instead.
#[test]
fn a_replaced_proof_is_dropped_without_readmission() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    std::fs::write(dir.path().join("hashes"), "11\n").unwrap();
    // The proved send's check finds the block replaced.
    let rpc = Mock::start(vec![(200, REORG_HEADER)]);
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let sink = || gated(&posts, &open, PostOutcome::DryRun);
    let follower = start(dir.path(), tools, [sink(), sink(), sink()]);
    let job = rpc_job(dir.path(), &rpc, 0x11);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert!(proof_of(dir.path(), BLOCK).exists());
    assert!(posts.of("/proofs/proved").is_empty());
    assert_eq!(posts.of("/proofs/queued"), [BLOCK]);
    assert_eq!(rpc.requests().len(), 1);
}

/// Invariant 1: status posts never hold up fetching, proving or publication.
#[test]
fn a_blocked_status_sink_never_delays_fetching_or_proving() {
    // Held queued and proving posts, then every post held.
    for hold_proved in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let (tools, release) = follower_tools(dir.path());
        std::fs::write(release, "").unwrap();
        let posts = Posts::default();
        let open = Arc::new(AtomicBool::new(false));
        let proved_open = Arc::new(AtomicBool::new(!hold_proved));
        let sink = || gated(&posts, &open, PostOutcome::DryRun);
        let proved = gated(&posts, &proved_open, PostOutcome::DryRun);
        let follower = start(dir.path(), tools, [sink(), sink(), proved]);
        let blocks = [BLOCK, BLOCK + 1, BLOCK + 2];
        for block in blocks {
            let job = follower_job(dir.path(), block, false);
            assert!(follower.enqueue(job, Timeline::new(block, None, SystemTime::now())));
            // Fetched and proved while the status posts are held.
            wait_for(&proof_of(dir.path(), block));
            if !hold_proved {
                // Published without waiting for their replies.
                let deadline = Instant::now() + Duration::from_secs(10);
                while !posts.of("/proofs/proved").contains(&block) {
                    assert!(Instant::now() < deadline, "block {block} was not published");
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
        open.store(true, Ordering::SeqCst);
        proved_open.store(true, Ordering::SeqCst);
        follower.shutdown().unwrap();
        // The queued post for the middle block gave way to the newer one.
        assert_eq!(posts.of("/proofs/queued"), [BLOCK, BLOCK + 2]);
        assert_eq!(posts.of("/proofs/proved"), blocks);
    }
}

/// Refuses every post, as an API that is down would.
struct Refusing(Posts);

impl Sink for Refusing {
    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        let block = body["block_number"].as_u64().unwrap();
        self.0.0.lock().unwrap().push((path.to_owned(), block));
        Err(format!("POST {path}: HTTP 503"))
    }

    fn dry_run(&self) -> bool {
        true
    }
}

/// Astra R3-7: failed status posts lose no block. The single-block mode runs
/// through this same follower.
#[test]
fn failed_status_posts_do_not_lose_the_block() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let verifier = Verifier::build(&tools, &dir.path().join("ethrex.elf"), dir.path(), 2).unwrap();
    let follower = start_follower(
        tools,
        None,
        verifier,
        Box::new(Refusing(posts.clone())),
        Box::new(Refusing(posts.clone())),
        vec![Box::new(gated(&posts, &open, PostOutcome::DryRun))],
    );
    let job = follower_job(dir.path(), BLOCK, false);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert_eq!(posts.of("/proofs/queued"), [BLOCK]);
    assert_eq!(posts.of("/proofs/proving"), [BLOCK]);
    assert_eq!(posts.of("/proofs/proved"), [BLOCK]);
}

/// Invariant 2: a new head is accepted at once while the prover is busy, and
/// the newest head wins.
#[test]
fn enqueue_never_waits_and_the_newest_head_wins() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let sink = || gated(&posts, &open, PostOutcome::DryRun);
    let follower = start(dir.path(), tools, [sink(), sink(), sink()]);
    let first = follower_job(dir.path(), BLOCK, false);
    assert!(follower.enqueue(first, Timeline::new(BLOCK, None, SystemTime::now())));
    let mut started = proof_of(dir.path(), BLOCK).into_os_string();
    started.push(".started");
    wait_for(Path::new(&started));

    let newer: Vec<_> = (1..=6).map(|i| BLOCK + i).collect();
    let (done, enqueued) = std::sync::mpsc::channel();
    let path = dir.path().to_owned();
    let heads = newer.clone();
    let enqueuer = std::thread::spawn(move || {
        let start = Instant::now();
        for block in heads {
            let job = follower_job(&path, block, block == BLOCK + 1);
            assert!(follower.enqueue(job, Timeline::new(block, None, SystemTime::now())));
        }
        done.send(start.elapsed()).unwrap();
        follower
    });
    let elapsed = enqueued
        .recv_timeout(Duration::from_secs(5))
        .expect("enqueue waited for the busy prover");
    assert!(elapsed < Duration::from_millis(500), "{elapsed:?}");
    let follower = enqueuer.join().unwrap();

    let newest = *newer.last().unwrap();
    wait_for(
        &dir.path()
            .join(format!("block-{newest}/input_{newest}.bin")),
    );
    std::thread::sleep(Duration::from_millis(300));
    std::fs::write(release, "").unwrap();
    wait_for(&proof_of(dir.path(), newest));
    follower.shutdown().unwrap();
    assert!(proof_of(dir.path(), BLOCK).exists());
    for block in &newer[..newer.len() - 1] {
        assert!(!proof_of(dir.path(), *block).exists(), "block {block}");
    }
    assert_eq!(posts.of("/proofs/proved"), [BLOCK, newest]);
}

/// The one exception to invariant 1: a queued 409 cancels the block. Known
/// before proving, it stops proving.
#[test]
fn a_queued_409_before_proving_stops_proving() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let posts = Posts::default();
    let open = Arc::new(AtomicBool::new(true));
    let follower = start(
        dir.path(),
        tools,
        [
            gated(&posts, &open, PostOutcome::AlreadyProved),
            gated(&posts, &open, PostOutcome::DryRun),
            gated(&posts, &open, PostOutcome::DryRun),
        ],
    );
    // The slow conversion lets the 409 arrive first.
    let job = follower_job(dir.path(), BLOCK, true);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert!(
        dir.path()
            .join(format!("block-{BLOCK}/input_{BLOCK}.bin"))
            .exists()
    );
    let mut started = proof_of(dir.path(), BLOCK).into_os_string();
    started.push(".started");
    assert!(!Path::new(&started).exists());
    assert_eq!(posts.of("/proofs/queued"), [BLOCK]);
    assert!(posts.of("/proofs/proving").is_empty());
    assert!(posts.of("/proofs/proved").is_empty());
}

/// A queued 409 that arrives while proving stops publication.
#[test]
fn a_queued_409_during_proving_stops_publication() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    let posts = Posts::default();
    let queued_open = Arc::new(AtomicBool::new(false));
    let open = Arc::new(AtomicBool::new(true));
    let follower = start(
        dir.path(),
        tools,
        [
            gated(&posts, &queued_open, PostOutcome::AlreadyProved),
            gated(&posts, &open, PostOutcome::DryRun),
            gated(&posts, &open, PostOutcome::DryRun),
        ],
    );
    let job = follower_job(dir.path(), BLOCK, false);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    let mut started = proof_of(dir.path(), BLOCK).into_os_string();
    started.push(".started");
    wait_for(Path::new(&started));
    queued_open.store(true, Ordering::SeqCst);
    std::fs::write(release, "").unwrap();
    follower.shutdown().unwrap();
    assert!(proof_of(dir.path(), BLOCK).exists());
    assert!(posts.of("/proofs/proved").is_empty());
}

/// Sends a proved body twice, as after a 429, calling `before_send` before
/// each attempt like `Http`; it opens `gate` after the first attempt.
struct Retrying {
    posts: Posts,
    gate: Arc<AtomicBool>,
}

impl Sink for Retrying {
    fn dry_run(&self) -> bool {
        true
    }

    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        self.post_checked(path, body, &mut || Ok(()), &mut |_| true)
    }

    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        _watch: &mut dyn FnMut(Attempt<'_>) -> bool,
    ) -> Result<PostOutcome, String> {
        let block = body["block_number"].as_u64().unwrap();
        for attempt in 0..2 {
            before_send()?;
            self.posts.0.lock().unwrap().push((path.to_owned(), block));
            if attempt == 0 {
                // The 429's backoff, during which the queued 409 arrives.
                self.gate.store(true, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(300));
            }
        }
        Ok(PostOutcome::DryRun)
    }
}

/// Astra R3-2: a queued 409 that arrives after the first proved send is
/// read before the retry, which is then not sent.
#[test]
fn a_queued_409_during_a_proved_retry_stops_the_retry() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let posts = Posts::default();
    let queued_open = Arc::new(AtomicBool::new(false));
    let open = Arc::new(AtomicBool::new(true));
    let verifier = Verifier::build(&tools, &dir.path().join("ethrex.elf"), dir.path(), 2).unwrap();
    let follower = start_follower(
        tools,
        None,
        verifier,
        Box::new(gated(&posts, &queued_open, PostOutcome::AlreadyProved)),
        Box::new(gated(&posts, &open, PostOutcome::DryRun)),
        vec![Box::new(Retrying {
            posts: posts.clone(),
            gate: Arc::clone(&queued_open),
        })],
    );
    let job = follower_job(dir.path(), BLOCK, false);
    assert!(follower.enqueue(job, Timeline::new(BLOCK, None, SystemTime::now())));
    follower.shutdown().unwrap();
    assert_eq!(posts.of("/proofs/queued"), [BLOCK]);
    assert_eq!(posts.of("/proofs/proved"), [BLOCK]);
    assert!(
        !dir.path()
            .join(format!("block-{BLOCK}/verify_{BLOCK}.log"))
            .exists()
    );
}

#[test]
fn a_reorg_blocks_publication_after_proving() {
    let dir = tempfile::tempdir().unwrap();
    let mut job = job(dir.path());
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    tools.replay = Some(script(
        dir.path(),
        "replay",
        &format!("printf '{{}}' > \"$7/cache_mainnet_{BLOCK}.json\""),
    ));
    let rpc = Mock::start(vec![(200, HEADER), (200, REORG_HEADER)]);
    job.witness = Witness::Rpc {
        url: rpc.url.clone(),
        fallback: None,
        network: "mainnet".into(),
    };
    let mut out = Vec::new();
    let mut log = Vec::new();
    assert!(
        run_block(&job, &tools, &mut DryRun::new(&mut out), &mut log)
            .unwrap()
            .is_none()
    );
    assert!(!String::from_utf8(out).unwrap().contains("/proofs/proved"));
    assert!(
        String::from_utf8(log)
            .unwrap()
            .contains(&format!("ETHPROOFS SKIP REORG block {BLOCK}"))
    );
    assert!(job.work_dir.join(format!("proof_{BLOCK}.bin")).exists());
    let requests = rpc.requests();
    assert_eq!(requests.len(), 2);
    assert!(
        requests
            .iter()
            .all(|r| r.body["method"] == "eth_getBlockByNumber")
    );
}

/// Invariant 4: a proved post retried after a rate limit is re-checked
/// against the chain, and a block replaced meanwhile is not published.
#[test]
fn a_retried_proved_post_rechecks_the_canonical_hash() {
    let dir = tempfile::tempdir().unwrap();
    let mut job = job(dir.path());
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    tools.replay = Some(script(
        dir.path(),
        "replay",
        &format!("printf '{{}}' > \"$7/cache_mainnet_{BLOCK}.json\""),
    ));
    // The selected head, the first send's check, then the retry's check.
    let rpc = Mock::start(vec![(200, HEADER), (200, HEADER), (200, REORG_HEADER)]);
    job.witness = Witness::Rpc {
        url: rpc.url.clone(),
        fallback: None,
        network: "mainnet".into(),
    };
    let mock = Mock::start(vec![(200, "{}"), (200, "{}"), (429, "")]);
    let mut log = Vec::new();
    let result = run_block(&job, &tools, &mut http(&mock.url), &mut log).unwrap();
    assert!(result.is_none());
    let paths: Vec<_> = mock.requests().into_iter().map(|r| r.path).collect();
    assert_eq!(paths.last().unwrap(), "/api/v0/proofs/proved");
    assert_eq!(paths.len(), 3);
    assert_eq!(rpc.requests().len(), 3);
    assert!(
        String::from_utf8(log)
            .unwrap()
            .contains(&format!("ETHPROOFS SKIP REORG block {BLOCK}"))
    );
}

/// Astra R1075 High: a hash from the primary decides before posting. It
/// has moved to another block and answers the final check in 2 s; a
/// fallback still on the proved block is never asked, and the proof is not
/// posted.
#[test]
fn a_stale_fallback_never_confirms_a_post_while_the_primary_is_slow() {
    let dir = tempfile::tempdir().unwrap();
    let mut job = job(dir.path());
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    tools.replay = Some(script(
        dir.path(),
        "replay",
        &format!("printf '{{}}' > \"$7/cache_mainnet_{BLOCK}.json\""),
    ));
    // The selected head at once, then the final check after 2 s.
    let calls = AtomicUsize::new(0);
    let rpc = Mock::start_observing(vec![(200, HEADER), (200, REORG_HEADER)], move |_| {
        if calls.fetch_add(1, Ordering::SeqCst) == 1 {
            std::thread::sleep(Duration::from_secs(2));
        }
    });
    let stale = Mock::start(vec![(200, HEADER)]);
    job.witness = Witness::Rpc {
        url: rpc.url.clone(),
        fallback: Some(stale.url.clone()),
        network: "mainnet".into(),
    };
    let mut out = Vec::new();
    let mut log = Vec::new();
    assert!(
        run_block(&job, &tools, &mut DryRun::new(&mut out), &mut log)
            .unwrap()
            .is_none()
    );
    assert!(!String::from_utf8(out).unwrap().contains("/proofs/proved"));
    assert!(
        String::from_utf8(log)
            .unwrap()
            .contains(&format!("ETHPROOFS SKIP REORG block {BLOCK}"))
    );
    assert_eq!(rpc.requests().len(), 2);
    assert!(stale.seen.lock().unwrap().is_empty());
}

/// Fable R2 M3: a failed canonical-hash read before the proved send is
/// retried, and the proof is posted once the chain confirms its block.
#[test]
fn a_failed_canonical_lookup_is_retried_before_dropping_a_proof() {
    let dir = tempfile::tempdir().unwrap();
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let mut job = job(dir.path());
    job.head_hash = Some(HASH);
    let rpc = from_rpc(
        dir.path(),
        &mut tools,
        &mut job,
        vec![(500, ""), (200, HEADER)],
    );
    let mut out = Vec::new();
    let report = run_block(&job, &tools, &mut DryRun::new(&mut out), &mut Vec::new()).unwrap();
    assert!(report.is_some());
    assert!(String::from_utf8(out).unwrap().contains("/proofs/proved"));
    assert_eq!(rpc.requests().len(), 2);
}

/// Fable R3 M1: a primary that answers HTTP errors or is rate limited no
/// longer stops the post. Two misses hand the check to the fallback, which
/// confirms the proved block because its next block is built on it.
#[test]
fn a_fallback_that_built_on_the_block_confirms_a_post_while_the_primary_errs() {
    for status in [503, 429] {
        let dir = tempfile::tempdir().unwrap();
        let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
        let mut job = job(dir.path());
        job.head_hash = Some(HASH);
        let rpc = from_rpc(
            dir.path(),
            &mut tools,
            &mut job,
            vec![(status, ""), (status, "")],
        );
        let fallback = Mock::start(vec![(200, HEADER), (200, CHILD_HEADER)]);
        if let Witness::Rpc { fallback: f, .. } = &mut job.witness {
            *f = Some(fallback.url.clone());
        }
        let mut out = Vec::new();
        let report = run_block(&job, &tools, &mut DryRun::new(&mut out), &mut Vec::new()).unwrap();
        assert!(report.is_some(), "{status}");
        assert!(
            String::from_utf8(out).unwrap().contains("/proofs/proved"),
            "{status}"
        );
        // Two attempts, or one if this port served a suspect primary
        // earlier in the run.
        assert!((1..=2).contains(&rpc.requests().len()), "{status}");
        let asked: Vec<_> = fallback
            .requests()
            .into_iter()
            .map(|request| request.body["params"][0].clone())
            .collect();
        assert_eq!(
            asked,
            [format!("0x{BLOCK:x}"), format!("0x{:x}", BLOCK + 1)],
            "{status}"
        );
    }
}

/// Invariant 4: a proof whose public output names another block, or whose
/// header names another profile, is not posted.
#[test]
fn a_proof_for_another_hash_or_profile_is_not_published() {
    let mut wrong_hash = proof();
    let hash_offset = wrong_hash.len() - 128;
    wrong_hash[hash_offset] ^= 1;
    let mut wrong_profile = proof();
    wrong_profile[9] = 3;
    for (fixture, refusal) in [
        (
            wrong_hash,
            format!("ETHPROOFS PROOF HASH MISMATCH block {BLOCK}"),
        ),
        (
            wrong_profile,
            "the proof's compression profile 3 is not the configured 2".into(),
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let job = job(dir.path());
        let tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
        std::fs::write(dir.path().join("proof-fixture.bin"), fixture).unwrap();
        let mut out = Vec::new();
        let err = run_block(&job, &tools, &mut DryRun::new(&mut out), &mut Vec::new()).unwrap_err();
        assert!(err.contains(&refusal), "{err}");
        assert!(!String::from_utf8(out).unwrap().contains("/proofs/proved"));
    }
}

#[test]
fn a_proof_is_posted_before_verification_and_retained_on_failure() {
    let dir = tempfile::tempdir().unwrap();
    let mut tools = fake_tools(dir.path(), BLOCK, "mainnet", 1);
    let mut job = job(dir.path());
    let _rpc = from_rpc(dir.path(), &mut tools, &mut job, vec![(200, HEADER); 2]);
    let verify_log = job.work_dir.join(format!("verify_{BLOCK}.log"));
    let mock = Mock::start_observing(
        vec![(200, "{}"), (200, "{}"), (200, r#"{"proof_id": 42}"#)],
        move |path| {
            if path == "/api/v0/proofs/proved" {
                assert!(!verify_log.exists());
            }
        },
    );
    let mut log = Vec::new();
    let report = run_block(&job, &tools, &mut http(&mock.url), &mut log)
        .unwrap()
        .unwrap();
    assert_eq!(
        mock.requests().last().unwrap().path,
        "/api/v0/proofs/proved"
    );
    assert_eq!(std::fs::read(&report.proof_path).unwrap(), proof());
    let log = String::from_utf8(log).unwrap();
    let failures: Vec<_> = log
        .lines()
        .filter(|line| line.starts_with("ETHPROOFS VERIFY FAILED AFTER POST"))
        .collect();
    assert_eq!(failures.len(), 1, "{log}");
    assert!(failures[0].starts_with(&format!(
        "ETHPROOFS VERIFY FAILED AFTER POST block {BLOCK} proof_id 42: "
    )));
    assert!(failures[0].ends_with(&format!("verify_{BLOCK}.log")));
}

#[test]
fn a_failed_fetch_is_queued_without_announcing_proving() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let mut job = job(dir.path());
    job.head_hash = Some(HASH);
    job.witness = Witness::Rpc {
        url: "http://127.0.0.1:1".into(),
        fallback: None,
        network: "mainnet".into(),
    };
    let mut out = Vec::new();
    let err = run_block(&job, &tools, &mut DryRun::new(&mut out), &mut Vec::new()).unwrap_err();
    assert!(err.contains("needs the ethrex-replay binary"), "{err}");
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains("/proofs/queued"), "{text}");
    assert!(!text.contains("/proofs/proving"), "{text}");
    assert!(!text.contains("/proofs/proved"), "{text}");
}

#[test]
fn a_witness_for_another_block_is_refused_before_proving() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK + 1, "mainnet", 0);
    let job = job(dir.path());
    let mut out = Vec::new();
    let mut sink = DryRun::new(&mut out);
    let err = run_block(&job, &tools, &mut sink, &mut Vec::new()).unwrap_err();
    assert!(err.contains("not block"), "{err}");
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("/proofs/proving"), "{text}");
    assert!(!text.contains("/proofs/proved"), "{text}");
    assert!(!job.work_dir.join(format!("proof_{BLOCK}.bin")).exists());
}

/// Invariant 4: the selected head and the converted block agree before the
/// proving post and before proving.
#[test]
fn a_head_hash_mismatch_is_refused_before_proving() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let mut job = job(dir.path());
    job.head_hash = Some([0x22; 32]);
    let mut out = Vec::new();
    let err = run_block(&job, &tools, &mut DryRun::new(&mut out), &mut Vec::new()).unwrap_err();
    assert!(
        err.contains(&format!("ETHPROOFS SKIP REORG block {BLOCK}"))
            && err.contains(&format!("not the selected head 0x{}", "22".repeat(32))),
        "{err}"
    );
    let text = String::from_utf8(out).unwrap();
    assert!(!text.contains("/proofs/proving"), "{text}");
    assert!(!job.work_dir.join(format!("prove_{BLOCK}.log")).exists());
    assert!(!job.work_dir.join(format!("proof_{BLOCK}.bin")).exists());
}

#[test]
fn a_cached_witness_for_another_network_is_refused_before_proving() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK, "sepolia", 0);
    let job = job(dir.path());
    let err = run_block(&job, &tools, &mut DryRun::new(Vec::new()), &mut Vec::new()).unwrap_err();
    assert!(
        err.contains("expected a mainnet witness, got sepolia"),
        "{err}"
    );
    assert!(!job.work_dir.join(format!("proof_{BLOCK}.bin")).exists());
}

#[test]
fn the_dry_run_pipeline_prints_three_stages() {
    let dir = tempfile::tempdir().unwrap();
    let tools = fake_tools(dir.path(), BLOCK, "mainnet", 0);
    let job = job(dir.path());
    let mut out = Vec::new();
    let mut sink = DryRun::new(&mut out);
    let report = run_block(&job, &tools, &mut sink, &mut Vec::new())
        .unwrap()
        .unwrap();
    assert_eq!(report.outcomes.len(), 3);
    assert!(
        report
            .outcomes
            .iter()
            .all(|(_, o)| *o == PostOutcome::DryRun)
    );
    let text = String::from_utf8(out).unwrap();
    assert_eq!(text.lines().count(), 3, "{text}");
}

/// A resident `cli` for [`follower_tools`]: one process proves every input it
/// reads (a proof of the hash byte the input names). `fail-next` or
/// `devfail-next` in `dir` fails the next block, the second on the card.
/// Every start of the process adds a line to `starts`.
fn resident(dir: &Path) -> ResidentProver {
    let cli = script(
        dir,
        "resident-cli",
        &format!(
            r#"echo start >> '{dir}/starts'
i=0
while IFS= read -r input; do
    i=$((i + 1))
    if [ -e '{dir}/fail-next' ]; then
        rm '{dir}/fail-next'
        printf 'BLOCK SERIES %s/?: %s · FAILED after 0.1s: guest panicked\n' "$i" "$input"
        continue
    fi
    if [ -e '{dir}/devfail-next' ]; then
        rm '{dir}/devfail-next'
        printf 'BLOCK SERIES %s/?: %s · FAILED after 0.1s: proving error: DeviceFailed {{ stage: "fused round" }}\n' "$i" "$input"
        continue
    fi
    cp "{dir}/proof-$(cat "$input").bin" "$6/$i.proof"
    printf 'BLOCK SERIES %s/?: %s · levels 1.000s · cycles 1 · proof %s/%s.proof\n' "$i" "$input" "$6" "$i"
done"#,
            dir = dir.display()
        ),
    );
    ResidentProver::start(&cli, &dir.join("ethrex.elf"), dir, 2, None).unwrap()
}

/// A follower on `prover` whose posts all succeed at once.
fn start_resident(dir: &Path, prover: ResidentProver, posts: &Posts) -> Follower {
    let (tools, release) = follower_tools(dir);
    std::fs::write(release, "").unwrap();
    let open = Arc::new(AtomicBool::new(true));
    let sink = || Box::new(gated(posts, &open, PostOutcome::DryRun));
    let verifier = Verifier::build(&tools, &dir.join("ethrex.elf"), dir, 2).unwrap();
    start_follower(tools, Some(prover), verifier, sink(), sink(), vec![sink()])
}

fn enqueue(follower: &Follower, dir: &Path, block: u64) {
    let job = follower_job(dir, block, false);
    assert!(follower.enqueue(job, Timeline::new(block, None, SystemTime::now())));
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while !done() {
        assert!(Instant::now() < deadline, "waiting for {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn wait_published(posts: &Posts, block: u64) {
    wait_until(&format!("block {block} published"), || {
        posts.of("/proofs/proved").contains(&block)
    });
}

/// Waits until the prover read the block that `marker` fails (the prover
/// clears the flag before it sends a block) and then flagged the next block
/// as a warm-up candidate again: the failure's effect on the fetcher.
fn failed_and_cold(dir: &Path, marker: &str, warmup_next: &AtomicBool) {
    wait_until("the failed block", || {
        !dir.join(marker).exists() && warmup_next.load(Ordering::SeqCst)
    });
}

fn starts(dir: &Path) -> usize {
    std::fs::read_to_string(dir.join("starts")).map_or(0, |s| s.lines().count())
}

/// A freshly started prover's first block pays its one-time setup: it is
/// proved, but no status at all goes out for it (not even queued).
#[test]
fn a_new_session_first_block_is_not_reported() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let follower = start_resident(dir.path(), resident(dir.path()), &posts);
    enqueue(&follower, dir.path(), BLOCK);
    wait_for(&proof_of(dir.path(), BLOCK));
    follower.shutdown().unwrap();
    assert!(posts.0.lock().unwrap().is_empty(), "{:?}", posts.0);
}

/// Every block after the warm-up block is reported as before.
#[test]
fn the_second_block_of_a_session_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let follower = start_resident(dir.path(), resident(dir.path()), &posts);
    enqueue(&follower, dir.path(), BLOCK);
    wait_for(&proof_of(dir.path(), BLOCK));
    enqueue(&follower, dir.path(), BLOCK + 1);
    wait_published(&posts, BLOCK + 1);
    follower.shutdown().unwrap();
    for stage in ["/proofs/queued", "/proofs/proving", "/proofs/proved"] {
        assert_eq!(posts.of(stage), [BLOCK + 1], "{stage}");
    }
    assert_eq!(starts(dir.path()), 1);
}

/// A replacement prover (after a device failure) is fresh too: its first
/// block is not reported, the one after it is.
#[test]
fn a_replacement_session_skips_its_first_block_again() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let follower = start_resident(dir.path(), resident(dir.path()), &posts);
    enqueue(&follower, dir.path(), BLOCK);
    wait_for(&proof_of(dir.path(), BLOCK));
    enqueue(&follower, dir.path(), BLOCK + 1);
    wait_published(&posts, BLOCK + 1);
    std::fs::write(dir.path().join("devfail-next"), "").unwrap();
    enqueue(&follower, dir.path(), BLOCK + 2);
    wait_until("the replacement prover", || starts(dir.path()) == 2);
    enqueue(&follower, dir.path(), BLOCK + 3);
    wait_for(&proof_of(dir.path(), BLOCK + 3));
    enqueue(&follower, dir.path(), BLOCK + 4);
    wait_published(&posts, BLOCK + 4);
    follower.shutdown().unwrap();
    // The failed block was announced by the warm session that failed it.
    for stage in ["/proofs/queued", "/proofs/proving"] {
        assert_eq!(
            posts.of(stage),
            [BLOCK + 1, BLOCK + 2, BLOCK + 4],
            "{stage}"
        );
    }
    assert_eq!(posts.of("/proofs/proved"), [BLOCK + 1, BLOCK + 4]);
    assert_eq!(starts(dir.path()), 2);
}

/// A failed first block does not use up the skip: the next block is the
/// warm-up block, and the one after it is reported.
#[test]
fn a_failed_first_block_keeps_the_skip() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let prover = resident(dir.path());
    let warmup_next = prover.warmup_next();
    let follower = start_resident(dir.path(), prover, &posts);
    std::fs::write(dir.path().join("fail-next"), "").unwrap();
    enqueue(&follower, dir.path(), BLOCK);
    failed_and_cold(dir.path(), "fail-next", &warmup_next);
    enqueue(&follower, dir.path(), BLOCK + 1);
    wait_for(&proof_of(dir.path(), BLOCK + 1));
    enqueue(&follower, dir.path(), BLOCK + 2);
    wait_published(&posts, BLOCK + 2);
    follower.shutdown().unwrap();
    for stage in ["/proofs/queued", "/proofs/proving", "/proofs/proved"] {
        assert_eq!(posts.of(stage), [BLOCK + 2], "{stage}");
    }
    assert!(!proof_of(dir.path(), BLOCK).exists());
    assert_eq!(starts(dir.path()), 1);
}

/// The single-block mode (`--block N`) reports its one block.
#[test]
fn a_single_requested_block_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let prover = resident(dir.path()).reporting_every_block();
    let follower = start_resident(dir.path(), prover, &posts);
    enqueue(&follower, dir.path(), BLOCK);
    follower.shutdown().unwrap();
    for stage in ["/proofs/queued", "/proofs/proving", "/proofs/proved"] {
        assert_eq!(posts.of(stage), [BLOCK], "{stage}");
    }
}

/// A block whose queued post was held back for an expected warm-up block,
/// but which turns out to be a normal one, sends no queued post at all: only
/// proving and proved, as every normal block does (EthProofs creates the
/// row on proving). Reached when the replacement budget is spent: the
/// session that lost its card is kept (warm), but the fetcher saw the next
/// block as a warm-up candidate.
#[test]
fn a_held_block_sends_proving_and_proved_only() {
    let dir = tempfile::tempdir().unwrap();
    let posts = Posts::default();
    let prover = resident(dir.path());
    let warmup_next = prover.warmup_next();
    let follower = start_resident(dir.path(), prover, &posts);
    let mut block = BLOCK;
    // Three replacements spend the budget: warm-up, then a device failure.
    for replacements in 1..=3 {
        enqueue(&follower, dir.path(), block);
        wait_for(&proof_of(dir.path(), block));
        std::fs::write(dir.path().join("devfail-next"), "").unwrap();
        enqueue(&follower, dir.path(), block + 1);
        wait_until("the replacement prover", || {
            starts(dir.path()) == replacements + 1
        });
        block += 2;
    }
    // The last replacement's warm-up, then a device failure it may not
    // replace: the warm session is kept, and the next block looks cold.
    enqueue(&follower, dir.path(), block);
    wait_for(&proof_of(dir.path(), block));
    std::fs::write(dir.path().join("devfail-next"), "").unwrap();
    enqueue(&follower, dir.path(), block + 1);
    failed_and_cold(dir.path(), "devfail-next", &warmup_next);
    let held = block + 2;
    enqueue(&follower, dir.path(), held);
    wait_published(&posts, held);
    follower.shutdown().unwrap();
    assert_eq!(starts(dir.path()), 4);
    let failed = [BLOCK + 1, BLOCK + 3, BLOCK + 5, BLOCK + 7];
    assert_eq!(posts.of("/proofs/queued"), failed);
    let announced: Vec<u64> = failed.iter().copied().chain([held]).collect();
    assert_eq!(posts.of("/proofs/proving"), announced);
    assert_eq!(posts.of("/proofs/proved"), [held]);
}

// ---- Several proofs published at once ----

/// A sink whose posts of the blocks in `held` wait until they are let go.
#[derive(Clone, Default)]
struct Holding {
    posts: Posts,
    /// The block whose first post panics, once let go.
    panics: Arc<Mutex<Option<u64>>>,
    held: Arc<Mutex<Vec<u64>>>,
    open: Arc<AtomicUsize>,
    most_open: Arc<AtomicUsize>,
}

impl Holding {
    fn new(held: impl IntoIterator<Item = u64>) -> Self {
        Self {
            held: Arc::new(Mutex::new(held.into_iter().collect())),
            ..Self::default()
        }
    }

    fn let_go(&self) {
        self.held.lock().unwrap().clear();
    }

    fn proved(&self) -> Vec<u64> {
        self.posts.of("/proofs/proved")
    }
}

impl Sink for Holding {
    fn dry_run(&self) -> bool {
        true
    }

    fn post(&mut self, path: &str, body: &Value) -> Result<PostOutcome, String> {
        let block = body["block_number"].as_u64().unwrap();
        self.posts.0.lock().unwrap().push((path.to_owned(), block));
        let open = self.open.fetch_add(1, Ordering::SeqCst) + 1;
        self.most_open.fetch_max(open, Ordering::SeqCst);
        wait_until("the held post", || {
            !self.held.lock().unwrap().contains(&block)
        });
        let panics = self.panics.lock().unwrap().take_if(|at| *at == block);
        assert!(panics.is_none(), "the sink panics");
        self.open.fetch_sub(1, Ordering::SeqCst);
        Ok(PostOutcome::DryRun)
    }
}

/// The client's follower, `PUBLISHERS` proofs at once, with `proved` as
/// every publisher's sink and free status posts recorded with its own.
fn start_publishing(dir: &Path, tools: Tools, proved: &Holding) -> Follower {
    let open = Arc::new(AtomicBool::new(true));
    let status = || Box::new(gated(&proved.posts, &open, PostOutcome::DryRun));
    let verifier = Verifier::build(&tools, &dir.join("ethrex.elf"), dir, 2).unwrap();
    let sinks = (0..PUBLISHERS)
        .map(|_| Box::new(proved.clone()) as Box<dyn Sink + Send>)
        .collect();
    start_follower(tools, None, verifier, status(), status(), sinks)
}

/// Enqueues `block` and waits until it is proved.
fn prove(follower: &Follower, dir: &Path, block: u64) {
    enqueue(follower, dir, block);
    wait_for(&proof_of(dir, block));
}

/// A send that gets no answer holds neither the next blocks' sends nor
/// fetching and proving, and each block's stages still go out in order.
#[test]
fn a_held_send_does_not_hold_the_next_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let proved = Holding::new([BLOCK]);
    let follower = start_publishing(dir.path(), tools, &proved);
    let blocks: Vec<u64> = (BLOCK..BLOCK + 10).collect();
    for &block in &blocks {
        prove(&follower, dir.path(), block);
        wait_published(&proved.posts, block);
    }
    // The first block's send is still open.
    assert_eq!(proved.held.lock().unwrap().len(), 1);
    assert!(proved.open.load(Ordering::SeqCst) >= 1);
    proved.let_go();
    follower.shutdown().unwrap();
    assert_eq!(proved.proved(), blocks);
    let posts = proved.posts.0.lock().unwrap();
    for block in blocks {
        let stages: Vec<_> = posts.iter().filter(|post| post.1 == block).collect();
        let stages: Vec<_> = stages.iter().map(|post| post.0.as_str()).collect();
        assert_eq!(
            stages,
            ["/proofs/queued", "/proofs/proving", "/proofs/proved"]
        );
    }
}

/// With every send held, `PUBLISHERS` are open and four proofs wait; the
/// next proof drops the oldest waiting one, and proving never stops. The
/// shutdown then sends everything else, once.
#[test]
fn held_sends_are_bounded_and_the_shutdown_sends_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let blocks = BLOCK..BLOCK + PUBLISHERS as u64 + 5;
    let proved = Holding::new(blocks.clone());
    let follower = start_publishing(dir.path(), tools, &proved);
    for block in blocks.clone() {
        prove(&follower, dir.path(), block);
        if block < BLOCK + PUBLISHERS as u64 {
            wait_published(&proved.posts, block);
        }
    }
    // The proof's file appears just before its hand-off.
    let dropped = BLOCK + PUBLISHERS as u64;
    let body = |block| {
        dir.path()
            .join(format!("block-{block}/proved_{block}.json"))
            .exists()
    };
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(proved.open.load(Ordering::SeqCst), PUBLISHERS);
    // Only the proofs being sent were read into memory.
    assert_eq!(blocks.clone().filter(|b| body(*b)).count(), PUBLISHERS);
    let release = {
        let proved = proved.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            proved.let_go();
        })
    };
    follower.shutdown().unwrap();
    release.join().unwrap();
    let mut sent = proved.proved();
    sent.sort_unstable();
    let expected: Vec<u64> = blocks.filter(|block| *block != dropped).collect();
    assert_eq!(sent, expected);
    assert_eq!(proved.most_open.load(Ordering::SeqCst), PUBLISHERS);
}

/// Two proofs of one height, as after a reorg: the second one waits until
/// the first one's publication ended, while other blocks go out.
#[test]
fn two_proofs_of_one_height_are_never_sent_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let proved = Holding::new([BLOCK]);
    let follower = start_publishing(dir.path(), tools, &proved);
    prove(&follower, dir.path(), BLOCK);
    wait_published(&proved.posts, BLOCK);
    let mut again = follower_job(dir.path(), BLOCK, false);
    again.work_dir = dir.path().join("block-again");
    let second = again.work_dir.join(format!("proof_{BLOCK}.bin"));
    assert!(follower.enqueue(again, Timeline::new(BLOCK, None, SystemTime::now())));
    wait_for(&second);
    prove(&follower, dir.path(), BLOCK + 1);
    wait_published(&proved.posts, BLOCK + 1);
    assert_eq!(proved.proved(), [BLOCK, BLOCK + 1]);
    proved.let_go();
    follower.shutdown().unwrap();
    assert_eq!(proved.proved(), [BLOCK, BLOCK + 1, BLOCK]);
}

/// Proofs sent together are still verified one at a time, so the host does
/// no more beside the prover than with one publisher.
#[test]
fn proofs_are_verified_one_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let (mut tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    tools.cli = script(
        dir.path(),
        "verifying-cli",
        &format!(
            r#"[ "$1" = verify ] || exec '{cli}' "$@"
mkdir '{dir}/verifying' || {{ : > '{dir}/overlap'; exit 1; }}
sleep 0.3
rmdir '{dir}/verifying'
echo done >> '{dir}/verified'"#,
            cli = tools.cli.display(),
            dir = dir.path().display()
        ),
    );
    let blocks = BLOCK..BLOCK + PUBLISHERS as u64;
    let proved = Holding::new(blocks.clone());
    let follower = start_publishing(dir.path(), tools, &proved);
    for block in blocks {
        prove(&follower, dir.path(), block);
        wait_published(&proved.posts, block);
    }
    proved.let_go();
    follower.shutdown().unwrap();
    assert!(!dir.path().join("overlap").exists());
    let verified = std::fs::read_to_string(dir.path().join("verified")).unwrap();
    assert_eq!(verified.lines().count(), PUBLISHERS);
}

/// A publisher that panics loses its own block only: a waiting proof of the
/// same height and every later block are published, and proving goes on. The
/// shutdown reports the panic.
#[test]
fn a_publisher_that_panics_stops_no_other() {
    let dir = tempfile::tempdir().unwrap();
    let (tools, release) = follower_tools(dir.path());
    std::fs::write(release, "").unwrap();
    let proved = Holding::new([BLOCK]);
    *proved.panics.lock().unwrap() = Some(BLOCK);
    let follower = start_publishing(dir.path(), tools, &proved);
    prove(&follower, dir.path(), BLOCK);
    wait_published(&proved.posts, BLOCK);
    let mut again = follower_job(dir.path(), BLOCK, false);
    again.work_dir = dir.path().join("block-again");
    let second = again.work_dir.join(format!("proof_{BLOCK}.bin"));
    assert!(follower.enqueue(again, Timeline::new(BLOCK, None, SystemTime::now())));
    wait_for(&second);
    proved.let_go();
    wait_until("the second proof of the height", || {
        proved.proved().len() == 2
    });
    for block in BLOCK + 1..BLOCK + 8 {
        prove(&follower, dir.path(), block);
        wait_published(&proved.posts, block);
    }
    assert_eq!(
        follower.shutdown().unwrap_err(),
        "a follower worker panicked"
    );
    let sent: Vec<u64> = [BLOCK].into_iter().chain(BLOCK..BLOCK + 8).collect();
    assert_eq!(proved.proved(), sent);
}

/// A sink that refuses every send of `bad`, and tries again for as long as
/// its check lets it. The first send waits for `go`.
struct NeverAccepts {
    bad: u64,
    posts: Posts,
    go: Arc<AtomicBool>,
}

impl Sink for NeverAccepts {
    fn dry_run(&self) -> bool {
        true
    }

    fn post(&mut self, _: &str, _: &Value) -> Result<PostOutcome, String> {
        unreachable!("a proof is posted with its check")
    }

    fn post_checked(
        &mut self,
        path: &str,
        body: &Value,
        before_send: &mut dyn FnMut() -> Result<(), String>,
        watch: &mut dyn FnMut(Attempt<'_>) -> bool,
    ) -> Result<PostOutcome, String> {
        let block = body["block_number"].as_u64().unwrap();
        loop {
            before_send()?;
            watch(Attempt::Start);
            self.posts.0.lock().unwrap().push((path.to_owned(), block));
            wait_until("the first answer", || self.go.load(Ordering::SeqCst));
            if block != self.bad {
                watch(Attempt::End("200"));
                return Ok(PostOutcome::DryRun);
            }
            if !watch(Attempt::End("503")) {
                return Err("another proof waits".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// A proof that keeps failing is retried on while nothing else waits, and
/// gives way after its three quick attempts once another proof does.
#[test]
fn a_failing_proof_gives_way_to_a_waiting_one() {
    for waits_from_the_start in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let (tools, release) = follower_tools(dir.path());
        std::fs::write(release, "").unwrap();
        let (posts, open) = (Posts::default(), Arc::new(AtomicBool::new(true)));
        let go = Arc::new(AtomicBool::new(!waits_from_the_start));
        let status = || Box::new(gated(&Posts::default(), &open, PostOutcome::DryRun));
        let verifier =
            Verifier::build(&tools, &dir.path().join("ethrex.elf"), dir.path(), 2).unwrap();
        let proved = NeverAccepts {
            bad: BLOCK,
            posts: posts.clone(),
            go: Arc::clone(&go),
        };
        let follower = start_follower(
            tools,
            None,
            verifier,
            status(),
            status(),
            vec![Box::new(proved)],
        );
        let tries = || {
            posts
                .of("/proofs/proved")
                .iter()
                .filter(|n| **n == BLOCK)
                .count()
        };
        prove(&follower, dir.path(), BLOCK);
        if !waits_from_the_start {
            wait_until("long retries", || tries() > 5);
        }
        prove(&follower, dir.path(), BLOCK + 1);
        // The proof's file appears just before its hand-off.
        std::thread::sleep(Duration::from_millis(200));
        go.store(true, Ordering::SeqCst);
        wait_published(&posts, BLOCK + 1);
        if waits_from_the_start {
            assert_eq!(tries(), 3);
        }
        let _ = follower.shutdown();
        assert_eq!(posts.of("/proofs/proved").last(), Some(&(BLOCK + 1)));
    }
}
